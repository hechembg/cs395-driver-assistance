"""Benchmark: every model x both feature sets on identical group-aware folds.

Protocol
  * outer CV: StratifiedGroupKFold(5) repeated with seeds [0, 1] -> 10 paired scores
  * tuning: RandomizedSearchCV (macro-F1) with an inner StratifiedGroupKFold(3)
    built from the *outer training fold only*
  * metrics on each outer test fold; inference time = feature extraction + model
  * stats: paired Wilcoxon signed-rank + Nadeau-Bengio corrected t-test, Holm-adjusted

Usage
  python -m src.benchmark            # run everything (resumes from cache)
  python -m src.benchmark --summary  # only rebuild tables/figures from cache
  python -m src.benchmark --quick    # smoke run on the small dataset
"""
from __future__ import annotations

import argparse
import json
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold

from .common import CFG, CLASSES, ROOT, SAFETY_CLASSES, path, quick_cfg, set_seed
from .features import assemble, load_blocks
from .models import CLASSICAL, PRETTY, SmallCNNClassifier, finalize, make_model

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
C = len(CLASSES)
MAIN_FEATURES = ["handcrafted", "cnn"]
FEAT_PRETTY = {"handcrafted": "HOG+color", "cnn": "ResNet18 emb.", "image": "raw pixels",
               "hog_only": "HOG only", "color_only": "color only",
               "hog+pixels": "HOG+color & pixels"}


# --------------------------------------------------------------------------- data + splits
def load_data(quick=False):
    proc = path("processed")
    sfx = "_quick" if quick else ""
    d = np.load(proc / f"crops{sfx}.npz")
    meta = pd.read_csv(proc / f"meta{sfx}.csv")
    return d["X"], d["y"], meta["group"].to_numpy(), meta


def outer_splits(y, groups, cfg):
    """Deterministic list of (seed, fold, train_idx, test_idx), shared by every model."""
    out = []
    for s in cfg["cv"]["repeat_seeds"]:
        skf = StratifiedGroupKFold(n_splits=cfg["cv"]["n_splits"], shuffle=True, random_state=s)
        for k, (tr, te) in enumerate(skf.split(np.zeros(len(y)), y, groups)):
            out.append((s, k, tr, te))
    return out


def inner_cv(y_tr, g_tr, seed, n):
    return list(StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed).split(
        np.zeros(len(y_tr)), y_tr, g_tr))


# --------------------------------------------------------------------------- metrics
def ece(y, proba, bins=15):
    conf, pred = proba.max(1), proba.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return e


def metrics(y, proba):
    pred = proba.argmax(1)
    labels = np.arange(C)
    m = dict(accuracy=accuracy_score(y, pred),
             macro_precision=precision_score(y, pred, labels=labels, average="macro", zero_division=0),
             macro_recall=recall_score(y, pred, labels=labels, average="macro", zero_division=0),
             macro_f1=f1_score(y, pred, labels=labels, average="macro", zero_division=0),
             ece=ece(y, proba))
    p = np.clip(proba, 1e-12, None)
    p = p / p.sum(1, keepdims=True)
    try:
        m["roc_auc_ovr"] = roc_auc_score(y, p, multi_class="ovr", average="macro", labels=labels)
    except ValueError:
        m["roc_auc_ovr"] = np.nan
    rec = recall_score(y, pred, labels=labels, average=None, zero_division=0)
    for c in SAFETY_CLASSES:
        m[f"recall_{c}"] = rec[CLASSES.index(c)]
    return m


# --------------------------------------------------------------------------- run one model
def run_classical(name, fs, X, y, groups, splits, cfg, feat_ms):
    rows, proba_all, params = [], np.zeros((len(cfg["cv"]["repeat_seeds"]), len(y), C), np.float32), {}
    for s, k, tr, te in splits:
        r_i = cfg["cv"]["repeat_seeds"].index(s)
        est, dist = make_model(name, s)
        t0 = time.perf_counter()
        if dist:
            search = RandomizedSearchCV(est, dist, n_iter=cfg["cv"]["n_iter"], scoring="f1_macro",
                                        cv=inner_cv(y[tr], groups[tr], s, cfg["cv"]["inner_splits"]),
                                        n_jobs=-1, random_state=s, refit=False)
            search.fit(X[tr], y[tr])
            best = search.best_params_
            est.set_params(**best)
        else:
            best = {}
        tune_time = time.perf_counter() - t0
        est = finalize(name, est)
        t0 = time.perf_counter()
        est.fit(X[tr], y[tr])
        train_time = time.perf_counter() - t0
        t0 = time.perf_counter()
        proba = est.predict_proba(X[te])
        model_ms = 1000 * (time.perf_counter() - t0) / len(te)
        infer_ms = model_ms + feat_ms
        full = np.zeros((len(te), C), np.float32)
        full[:, est.classes_] = proba
        proba_all[r_i, te] = full
        params[f"{s}_{k}"] = {kk: (vv.item() if hasattr(vv, "item") else vv) for kk, vv in best.items()}
        rows.append(dict(model=name, features=fs, seed=s, fold=k, train_time_s=train_time,
                         tune_time_s=tune_time, infer_ms_per_img=infer_ms, model_ms_per_img=model_ms,
                         **metrics(y[te], full)))
        print(f"  {name:16s} {fs:12s} seed={s} fold={k}  F1={rows[-1]['macro_f1']:.3f}  "
              f"train={train_time:.1f}s tune={tune_time:.0f}s", flush=True)
    return rows, proba_all, params


def run_cnn(Ximg, y, groups, splits, cfg):
    import torch
    torch.set_num_threads(max(1, __import__("os").cpu_count() // 2))
    rows, proba_all = [], np.zeros((len(cfg["cv"]["repeat_seeds"]), len(y), C), np.float32)
    mdir = path("models") / "cnn_folds"
    mdir.mkdir(exist_ok=True)
    c = cfg["cnn"]
    for s, k, tr, te in splits:
        set_seed(s)
        r_i = cfg["cv"]["repeat_seeds"].index(s)
        m = SmallCNNClassifier(C, s, c["epochs"], c["batch_size"], c["lr"], c["input"])
        m.fit(Ximg[tr], y[tr], groups[tr])
        t0 = time.perf_counter()
        proba = m.predict_proba(Ximg[te])
        infer_ms = 1000 * (time.perf_counter() - t0) / len(te)
        proba_all[r_i, te] = proba
        torch.save(m.net.state_dict(), mdir / f"cnn_{s}_{k}.pt")
        rows.append(dict(model="small_cnn", features="image", seed=s, fold=k, train_time_s=m.train_time_,
                         tune_time_s=0.0, infer_ms_per_img=infer_ms, model_ms_per_img=infer_ms,
                         **metrics(y[te], proba)))
        print(f"  small_cnn        image        seed={s} fold={k}  F1={rows[-1]['macro_f1']:.3f}  "
              f"train={m.train_time_:.0f}s", flush=True)
    return rows, proba_all


# --------------------------------------------------------------------------- driver
def run(quick=False, only=None):
    cfg = quick_cfg(quick)
    set_seed()
    X, y, groups, meta = load_data(quick)
    splits = outer_splits(y, groups, cfg)
    cache = path("models") / ("bench_cache_quick" if quick else "bench_cache")
    cache.mkdir(exist_ok=True)
    np.savez(cache / "splits.npz", **{f"{s}_{k}": te for s, k, tr, te in splits})
    blocks = load_blocks(quick)
    feat_ms = json.loads((path("tables") / "feature_extraction_ms.json").read_text(encoding="utf-8"))
    jobs = [(m, fs) for fs in MAIN_FEATURES for m in CLASSICAL] + [("small_cnn", "image")]
    for name, fs in jobs:
        if only and name not in only:
            continue
        key = f"{name}__{fs}"
        if (cache / f"{key}.csv").exists():
            print(f"[cached] {key}")
            continue
        print(f"[run] {key}", flush=True)
        if name == "small_cnn":
            rows, proba = run_cnn(X, y, groups, splits, cfg)
            params = {}
        else:
            rows, proba, params = run_classical(name, fs, assemble(blocks, fs), y, groups, splits, cfg,
                                                feat_ms[fs])
        np.save(cache / f"{key}_proba.npy", proba)
        (cache / f"{key}_params.json").write_text(encoding="utf-8", data=json.dumps(params, indent=1))
        pd.DataFrame(rows).to_csv(cache / f"{key}.csv", index=False)
    summarize(quick)


# --------------------------------------------------------------------------- statistics + tables
def nadeau_bengio(d, n_train, n_test):
    n = len(d)
    var = np.var(d, ddof=1)
    if var == 0:
        return 0.0 if np.mean(d) == 0 else 1e-12
    t = np.mean(d) / np.sqrt((1 / n + n_test / n_train) * var)
    return 2 * stats.t.sf(abs(t), df=n - 1)


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0
    for rank, i in enumerate(order):
        running = max(running, min(1, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


METRIC_COLS = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "roc_auc_ovr", "ece",
               "recall_pedestrian", "recall_cyclist", "recall_stop", "recall_traffic_light_red",
               "recall_children_crossing", "train_time_s", "infer_ms_per_img", "model_ms_per_img"]


def label(model, fs):
    return f"{PRETTY[model]} [{FEAT_PRETTY[fs]}]"


def summarize(quick=False):
    cache = path("models") / ("bench_cache_quick" if quick else "bench_cache")
    tables, figs = path("tables"), path("figures")
    sfx = "_quick" if quick else ""
    folds = pd.concat([pd.read_csv(f) for f in sorted(cache.glob("*.csv"))], ignore_index=True)
    folds.to_csv(tables / f"benchmark_folds{sfx}.csv", index=False)
    folds["label"] = [label(m, f) for m, f in zip(folds.model, folds.features)]
    agg = folds.groupby("label")[METRIC_COLS].agg(["mean", "std"])
    order = agg[("macro_f1", "mean")].sort_values(ascending=False).index
    agg = agg.loc[order]
    best = order[0]

    # paired tests vs. best model on identical folds
    _, y, groups, _ = load_data(quick)
    n_test = len(y) / CFG["cv"]["n_splits"]
    n_train = len(y) - n_test
    piv = folds.pivot_table(index=["seed", "fold"], columns="label", values="macro_f1")
    pw, pnb = {}, {}
    for lab in order[1:]:
        d = piv[best] - piv[lab]
        pw[lab] = stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0
        pnb[lab] = nadeau_bengio(d.to_numpy(), n_train, n_test)
    labs = list(order[1:])
    pw_h = dict(zip(labs, holm([pw[l] for l in labs])))
    pnb_h = dict(zip(labs, holm([pnb[l] for l in labs])))

    # CSV (numeric) + Markdown (formatted)
    flat = agg.copy()
    flat.columns = [f"{a}_{b}" for a, b in flat.columns]
    flat["p_wilcoxon_holm"] = [np.nan if l == best else pw_h[l] for l in flat.index]
    flat["p_nadeau_bengio_holm"] = [np.nan if l == best else pnb_h[l] for l in flat.index]
    flat.index.name = "model"
    flat.to_csv(tables / f"benchmark_summary{sfx}.csv")

    show = {"accuracy": "Acc", "macro_precision": "Macro-P", "macro_recall": "Macro-R", "macro_f1": "Macro-F1",
            "roc_auc_ovr": "ROC-AUC", "ece": "ECE", "recall_pedestrian": "Rec ped.",
            "recall_cyclist": "Rec cyclist", "recall_stop": "Rec stop", "recall_traffic_light_red": "Rec red light",
            "recall_children_crossing": "Rec children", "train_time_s": "Train s", "infer_ms_per_img": "Infer ms/img",
            "model_ms_per_img": "Model-only ms/img"}
    md = pd.DataFrame(index=order)
    for k, v in show.items():
        prec = 1 if k == "train_time_s" else 3 if k == "model_ms_per_img" else 2 if k == "infer_ms_per_img" else 3
        md[v] = [f"{agg.loc[l, (k, 'mean')]:.{prec}f} ± {agg.loc[l, (k, 'std')]:.{prec}f}" for l in order]
    md["p (Wilcoxon, Holm)"] = ["best" if l == best else f"{pw_h[l]:.3g}" for l in order]
    md["p (N-B t, Holm)"] = ["best" if l == best else f"{pnb_h[l]:.3g}" for l in order]
    md.index.name = "Model [features]"
    n_scores = folds.groupby("label").size().iloc[0]
    header = (f"Mean ± std over {n_scores} outer folds ({len(folds.seed.unique())} repeats × "
              f"{CFG['cv']['n_splits']}-fold StratifiedGroupKFold). p-values: best model vs. each model on "
              f"macro-F1, Holm-adjusted. Inference time includes feature extraction.\n\n")
    (tables / f"benchmark_summary{sfx}.md").write_text(encoding="utf-8", data=header + md.to_markdown())
    print(header + md[["Macro-F1", "Acc", "ROC-AUC", "Rec ped.", "Rec stop", "Rec red light",
                       "Infer ms/img", "p (Wilcoxon, Holm)"]].to_markdown())

    _figures(folds, order, cache, y, figs, sfx)


def _figures(folds, order, cache, y, figs, sfx):
    sns.set_theme(style="whitegrid", font_scale=0.9)
    # 1) macro-F1 per model with fold dots
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.boxplot(data=folds, y="label", x="macro_f1", order=order, color="#cfe2f3", ax=ax, fliersize=0)
    sns.stripplot(data=folds, y="label", x="macro_f1", order=order, color="#1f4e79", size=3, ax=ax)
    ax.set(xlabel="Macro-F1 (outer test folds)", ylabel="", title="Benchmark: macro-F1 over 10 group-aware folds")
    fig.tight_layout()
    fig.savefig(figs / f"bench_macro_f1{sfx}.png", dpi=150)
    plt.close(fig)

    # 2) safety-critical recall
    rec = folds.groupby("label")[[f"recall_{c}" for c in SAFETY_CLASSES]].mean().loc[order]
    rec.columns = SAFETY_CLASSES
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.heatmap(rec, annot=True, fmt=".2f", cmap="RdYlGn", vmin=0.5, vmax=1, ax=ax, cbar_kws={"label": "recall"})
    ax.set(title="Recall on safety-critical classes (mean over folds)", ylabel="")
    fig.tight_layout()
    fig.savefig(figs / f"bench_safety_recall{sfx}.png", dpi=150)
    plt.close(fig)

    # 3) calibration (top-label reliability) for every non-trivial model, repeat 0
    keys = {label(*f.stem.replace("_proba", "").split("__")): f for f in cache.glob("*_proba.npy")}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, fs_name in zip(axes, ["HOG+color", "ResNet18"]):  # small CNN is drawn in the 2nd panel
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        for lab in order:
            if "Majority" in lab or (fs_name not in lab and not ("raw pixels" in lab and fs_name == "ResNet18")):
                continue
            p = np.load(keys[lab])[0]
            conf, pred = p.max(1), p.argmax(1)
            bins = np.linspace(0, 1, 11)
            idx = np.clip(np.digitize(conf, bins) - 1, 0, 9)
            xs, ys = [], []
            for b in range(10):
                m = idx == b
                if m.sum() >= 20:
                    xs.append(conf[m].mean())
                    ys.append((pred[m] == y[m]).mean())
            ax.plot(xs, ys, "o-", ms=3, label=lab.split(" [")[0] + f" (ECE={ece(y, p):.3f})")
        ax.set(title=f"Reliability: {fs_name} features" + (" (+ small CNN)" if fs_name == "ResNet18" else ""), xlabel="predicted confidence (top class)",
               ylabel="observed accuracy")
        ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(figs / f"bench_calibration{sfx}.png", dpi=150)
    plt.close(fig)

    # 4) confusion matrices: best overall + best handcrafted
    best_hc = next(l for l in order if "HOG+color" in l)
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    for ax, lab in zip(axes, [order[0], best_hc]):
        p = np.load(keys[lab])[0]
        cm = confusion_matrix(y, p.argmax(1), labels=range(C), normalize="true")
        sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES,
                    ax=ax, cbar=False, annot_kws={"size": 7})
        ax.set(title=f"{lab} (row-normalised)", xlabel="predicted", ylabel="true")
    fig.tight_layout()
    fig.savefig(figs / f"bench_confusion{sfx}.png", dpi=150)
    plt.close(fig)

    # 5) per-class F1 heatmap
    rows = {}
    for lab in order:
        if "Majority" in lab:
            continue
        p = np.load(keys[lab])[0]
        rows[lab] = f1_score(y, p.argmax(1), labels=range(C), average=None, zero_division=0)
    df = pd.DataFrame(rows, index=CLASSES).T
    fig, ax = plt.subplots(figsize=(13, 6))
    sns.heatmap(df, annot=True, fmt=".2f", cmap="viridis", vmin=0.4, vmax=1, ax=ax, annot_kws={"size": 7})
    ax.set(title="Per-class F1 (pooled out-of-fold predictions, repeat 0)", ylabel="")
    fig.tight_layout()
    fig.savefig(figs / f"bench_per_class_f1{sfx}.png", dpi=150)
    plt.close(fig)

    # 6) accuracy vs. latency trade-off
    agg = folds.groupby("label")[["macro_f1", "infer_ms_per_img", "train_time_s"]].mean().loc[order]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for lab, r in agg.iterrows():
        if "Majority" in lab:
            continue
        mk = "o" if "HOG" in lab else "s" if "ResNet" in lab else "^"
        ax.scatter(r.infer_ms_per_img, r.macro_f1, marker=mk, s=50)
        ax.annotate(lab.split(" [")[0], (r.infer_ms_per_img, r.macro_f1), fontsize=7, xytext=(4, 2),
                    textcoords="offset points")
    ax.set_xscale("log")
    ax.set(xlabel="inference ms / image (incl. feature extraction, log)", ylabel="macro-F1",
           title="Accuracy vs. latency (o HOG+color, s ResNet18, ^ CNN)")
    fig.tight_layout()
    fig.savefig(figs / f"bench_latency_tradeoff{sfx}.png", dpi=150)
    plt.close(fig)


def imbalance_ablation(quick=False):
    """Justify the imbalance strategy: LogReg with no correction vs class weights vs SMOTE,
    same folds, C tuned in the inner folds for each variant."""
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    from scipy.stats import loguniform
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    from .models import _pre
    cfg = quick_cfg(quick)
    X, y, groups, _ = load_data(quick)
    blocks = load_blocks(quick)
    rows = []
    for fs in MAIN_FEATURES:
        Xf = assemble(blocks, fs)
        for variant in ["none", "class_weight", "smote"]:
            for s, k, tr, te in outer_splits(y, groups, cfg):
                if variant == "smote":
                    pipe = ImbPipeline(_pre(s) + [("smote", SMOTE(random_state=s)),
                                                  ("clf", LogisticRegression(max_iter=3000))])
                else:
                    pipe = Pipeline(_pre(s) + [("clf", LogisticRegression(
                        max_iter=3000, class_weight="balanced" if variant == "class_weight" else None))])
                t0 = time.perf_counter()
                srch = RandomizedSearchCV(pipe, {"clf__C": loguniform(1e-3, 1e2)}, n_iter=cfg["cv"]["n_iter"],
                                          scoring="f1_macro", n_jobs=-1, random_state=s,
                                          cv=inner_cv(y[tr], groups[tr], s, cfg["cv"]["inner_splits"])
                                          ).fit(Xf[tr], y[tr])
                p = srch.predict_proba(Xf[te])
                rec = recall_score(y[te], p.argmax(1), labels=range(C), average=None, zero_division=0)
                m = metrics(y[te], p)
                rows.append(dict(features=fs, variant=variant, seed=s, fold=k, macro_f1=m["macro_f1"],
                                 macro_recall=m["macro_recall"], worst_class_recall=rec.min(),
                                 safety_recall=np.mean([m[f"recall_{c}"] for c in SAFETY_CLASSES]),
                                 time_s=time.perf_counter() - t0))
            print(f"  imbalance {fs} {variant} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(path("tables") / "imbalance_ablation_folds.csv", index=False)
    g = df.groupby(["features", "variant"])[["macro_f1", "macro_recall", "worst_class_recall",
                                             "safety_recall", "time_s"]]
    t = g.mean().round(3).astype(str) + " ± " + g.std().round(3).astype(str)
    (path("tables") / "imbalance_ablation.md").write_text(encoding="utf-8", data=
        "Logistic regression, 10 outer folds, C tuned per variant in the inner folds.\n\n" + t.to_markdown())
    print(t.to_markdown())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--imbalance", action="store_true")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    if a.summary:
        summarize(a.quick)
    elif a.imbalance:
        imbalance_ablation(a.quick)
    else:
        run(a.quick, a.only)
