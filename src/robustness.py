"""Contribution track D: robustness and ablation.

All experiments reuse repeat-0 outer folds from the benchmark and the
hyper-parameters tuned *in that fold*. Models are trained on clean training
folds; corruptions are applied to the test fold only.

  1. Synthetic driving conditions (5 corruptions x 3 severities)
  2. Feature ablation: HOG only vs colour only vs HOG+colour vs ResNet18 embeddings
  3. Real distribution shifts:
       a. occlusion: Udacity crops flagged `occluded` (never used in training)
       b. distance:  train on near/large crops only, test on far/small crops
       c. collection: GTSRB-trained sign classes tested on signs cut from GTSDB scenes

Usage: python -m src.robustness [--part corruptions|ablation|shift|summary]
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
from scipy.ndimage import uniform_filter1d
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import RandomizedSearchCV

from .benchmark import FEAT_PRETTY, inner_cv, load_data, metrics, outer_splits
from .common import CFG, CLASSES, SAFETY_CLASSES, path, set_seed
from .features import FEATURE_SETS, assemble, compute_all, load_blocks
from .models import PRETTY, SmallCNNClassifier, finalize, make_model

warnings.filterwarnings("ignore")
C = len(CLASSES)
MODELS = ["logreg", "knn", "random_forest", "lightgbm", "svm_rbf"]
SEV = CFG["robustness"]["severities"]


# --------------------------------------------------------------------------- corruptions
def low_light(X, s, rng):     # night / tunnel: global brightness reduction
    return X.astype(np.float32) / 255 * {1: 0.5, 2: 0.3, 3: 0.15}[s]


def noise(X, s, rng):         # rain / sensor noise at night
    return X.astype(np.float32) / 255 + rng.normal(0, {1: 0.04, 2: 0.08, 3: 0.16}[s], X.shape)


def motion_blur(X, s, rng):   # horizontal motion blur (ego-motion / panning)
    return uniform_filter1d(X.astype(np.float32) / 255, size={1: 3, 2: 5, 3: 9}[s], axis=2, mode="reflect")


def fog(X, s, rng):           # contrast reduction towards a light-grey haze
    a = {1: 0.35, 2: 0.55, 3: 0.75}[s]
    return X.astype(np.float32) / 255 * (1 - a) + a * 0.8


def occlusion(X, s, rng):     # random patch (mud, another object) covering 10/25/40 % of the crop
    Y = X.astype(np.float32) / 255
    n, h, w, _ = X.shape
    side = int(round(np.sqrt({1: 0.10, 2: 0.25, 3: 0.40}[s]) * h))
    xs, ys = rng.integers(0, w - side + 1, n), rng.integers(0, h - side + 1, n)
    col = rng.uniform(0, 1, (n, 3))
    for i in range(n):
        Y[i, ys[i]:ys[i] + side, xs[i]:xs[i] + side] = col[i]
    return Y


CORRUPTIONS = {"low_light": low_light, "noise": noise, "motion_blur": motion_blur, "fog": fog,
               "occlusion": occlusion}


def corrupt(X, name, s):
    rng = np.random.default_rng(CFG["seed"] * 100 + s + 10 * list(CORRUPTIONS).index(name))
    return (np.clip(CORRUPTIONS[name](X, s, rng), 0, 1) * 255).round().astype(np.uint8)


def corrupted_blocks(X, name, s):
    f = path("processed") / "robust" / f"{name}_{s}.npz"
    f.parent.mkdir(exist_ok=True)
    if f.exists():
        d = np.load(f)
        return {k: d[k] for k in d.files}
    t = time.perf_counter()
    blocks, _ = compute_all(corrupt(X, name, s))
    np.savez_compressed(f, **blocks)
    print(f"  features for {name} s={s}: {time.perf_counter() - t:.0f}s", flush=True)
    return blocks


# --------------------------------------------------------------------------- fitted models per fold
def bench_params(model, fs, s, k):
    p = path("models") / "bench_cache" / f"{model}__{fs}_params.json"
    return json.loads(p.read_text(encoding="utf-8"))[f"{s}_{k}"]


def fit_fold(model, fs, Xf, y, tr, s, k, params=None):
    est, _ = make_model(model, s)
    est.set_params(**(bench_params(model, fs, s, k) if params is None else params))
    if model in ("random_forest", "lightgbm"):
        # n_jobs=1 only made sense inside the parallel search; a single refit can use all cores
        est.set_params(clf__n_jobs=-1)
    return finalize(model, est).fit(Xf[tr], y[tr])


def load_cnn(s, k):
    import torch
    c = CFG["cnn"]
    m = SmallCNNClassifier(C, s, c["epochs"], c["batch_size"], c["lr"], c["input"])
    m.net = m._net()
    m.net.load_state_dict(torch.load(path("models") / "cnn_folds" / f"cnn_{s}_{k}.pt"))
    return m


def proba_full(est, Xte):
    p = est.predict_proba(Xte)
    if hasattr(est, "classes_") and len(est.classes_) != C:
        full = np.zeros((len(Xte), C), np.float32)
        full[:, est.classes_] = p
        return full
    return p


# --------------------------------------------------------------------------- 1. corruptions
def run_corruptions(X, y, groups, splits, blocks):
    rows = []
    conds = [("clean", 0)] + [(c, s) for c in CORRUPTIONS for s in SEV]
    cblocks = {cs: (blocks if cs[0] == "clean" else corrupted_blocks(X, *cs)) for cs in conds}
    Ximgs = {cs: (X if cs[0] == "clean" else corrupt(X, *cs)) for cs in conds}
    for s, k, tr, te in splits:
        t0 = time.perf_counter()
        for fs in ["handcrafted", "cnn"]:
            Xf = assemble(blocks, fs)
            for model in MODELS:
                est = fit_fold(model, fs, Xf, y, tr, s, k)
                for cs in conds:
                    p = proba_full(est, assemble(cblocks[cs], fs)[te])
                    rows.append(dict(model=model, features=fs, corruption=cs[0], severity=cs[1], fold=k,
                                     **metrics(y[te], p)))
        cnn = load_cnn(s, k)
        for cs in conds:
            rows.append(dict(model="small_cnn", features="image", corruption=cs[0], severity=cs[1], fold=k,
                             **metrics(y[te], cnn.predict_proba(Ximgs[cs][te]))))
        print(f"  corruptions fold {k} done in {time.perf_counter() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(path("tables") / "robustness_folds.csv", index=False)
    return df


# --------------------------------------------------------------------------- 2. feature ablation
ABL_MODELS = ["logreg", "random_forest", "svm_rbf"]


def run_ablation(X, y, groups, splits, blocks):
    rows = []
    conds = [("clean", 0)] + [(c, s) for c in CORRUPTIONS for s in SEV]
    cblocks = {cs: (blocks if cs[0] == "clean" else corrupted_blocks(X, *cs)) for cs in conds}
    for s, k, tr, te in splits:
        for fs in ["hog_only", "color_only", "handcrafted", "cnn"]:
            Xf = assemble(blocks, fs)
            # colour-only has 56 dims < 128: PCA then keeps every dimension (a pure rotation)
            k_pca = min(CFG["features"]["pca_components"], Xf.shape[1])
            for model in ABL_MODELS:
                if fs in ("handcrafted", "cnn"):
                    params = None
                else:                         # tune inside the training fold, like the benchmark
                    est, dist = make_model(model, s)
                    est.set_params(pca__n_components=k_pca)
                    srch = RandomizedSearchCV(est, dist, n_iter=4, scoring="f1_macro", n_jobs=-1, random_state=s,
                                              cv=inner_cv(y[tr], groups[tr], s, CFG["cv"]["inner_splits"]),
                                              refit=False).fit(Xf[tr], y[tr])
                    params = {**srch.best_params_, "pca__n_components": k_pca}
                est = fit_fold(model, fs, Xf, y, tr, s, k, params)
                for cs in conds:
                    p = proba_full(est, assemble(cblocks[cs], fs)[te])
                    m = metrics(y[te], p)
                    rows.append(dict(model=model, features=fs, corruption=cs[0], severity=cs[1], fold=k,
                                     macro_f1=m["macro_f1"], accuracy=m["accuracy"]))
        print(f"  ablation fold {k} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(path("tables") / "ablation_folds.csv", index=False)
    return df


# --------------------------------------------------------------------------- 3. distribution shifts
def shift_blocks(name):
    f = path("processed") / f"shift_{name}_features.npz"
    d = np.load(path("processed") / f"shift_{name}.npz")
    if not f.exists():
        b, _ = compute_all(d["X"])
        np.savez_compressed(f, **b)
    fb = np.load(f)
    return d["X"], d["y"], {k: fb[k] for k in fb.files}


def run_shift(X, y, groups, meta, splits, blocks):
    proc = path("processed")
    occ_X, occ_y, occ_b = shift_blocks("occluded")
    occ_g = pd.read_csv(proc / "shift_occluded.csv")["group"].to_numpy()
    db_X, db_y, db_b = shift_blocks("gtsdb_signs")
    side = meta["box_side"].to_numpy()
    ud_classes = [CLASSES.index(c) for c in ["car", "truck", "pedestrian", "cyclist",
                                             "traffic_light_red", "traffic_light_green"]]
    sign_classes = sorted(set(db_y))
    rows = []

    def add(exp, cond, model, fs, k, yt, p, labels):
        pred = p.argmax(1)
        rows.append(dict(experiment=exp, condition=cond, model=model, features=fs, fold=k,
                         accuracy=(pred == yt).mean(),
                         macro_f1=f1_score(yt, pred, labels=labels, average="macro", zero_division=0),
                         **{f"recall_{CLASSES[c]}": recall_score(yt, pred, labels=[c], average="macro",
                                                                 zero_division=0)
                            for c in labels if CLASSES[c] in SAFETY_CLASSES}))

    for s, k, tr, te in splits:
        train_groups = set(groups[tr])
        occ_te = np.array([g not in train_groups for g in occ_g])
        te_ud = te[np.isin(y[te], ud_classes)]
        te_sign = te[np.isin(y[te], sign_classes)]
        # size split: class-wise median of the *training* fold
        med = pd.Series(side[tr]).groupby(y[tr]).median()
        large_tr = tr[side[tr] >= med.loc[y[tr]].to_numpy()]
        small_te = te[side[te] < med.reindex(y[te]).to_numpy()]

        for fs in ["handcrafted", "cnn"]:
            Xf = assemble(blocks, fs)
            for model in MODELS:
                est = fit_fold(model, fs, Xf, y, tr, s, k)
                add("occlusion", "clean (same classes)", model, fs, k, y[te_ud], proba_full(est, Xf[te_ud]), ud_classes)
                add("occlusion", "occluded", model, fs, k, occ_y[occ_te],
                    proba_full(est, assemble(occ_b, fs)[occ_te]), ud_classes)
                add("collection", "GTSRB test signs", model, fs, k, y[te_sign], proba_full(est, Xf[te_sign]),
                    sign_classes)
                add("collection", "GTSDB scene signs", model, fs, k, db_y, proba_full(est, assemble(db_b, fs)),
                    sign_classes)
                add("distance", "train all -> test far", model, fs, k, y[small_te],
                    proba_full(est, Xf[small_te]), list(range(C)))
                est_l = fit_fold(model, fs, Xf, y, large_tr, s, k)
                add("distance", "train near -> test far", model, fs, k, y[small_te],
                    proba_full(est_l, Xf[small_te]), list(range(C)))
        cnn = load_cnn(s, k)
        add("occlusion", "clean (same classes)", "small_cnn", "image", k, y[te_ud], cnn.predict_proba(X[te_ud]), ud_classes)
        add("occlusion", "occluded", "small_cnn", "image", k, occ_y[occ_te], cnn.predict_proba(occ_X[occ_te]), ud_classes)
        add("collection", "GTSRB test signs", "small_cnn", "image", k, y[te_sign], cnn.predict_proba(X[te_sign]), sign_classes)
        add("collection", "GTSDB scene signs", "small_cnn", "image", k, db_y, cnn.predict_proba(db_X), sign_classes)
        add("distance", "train all -> test far", "small_cnn", "image", k, y[small_te], cnn.predict_proba(X[small_te]),
            list(range(C)))
        print(f"  shift fold {k} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(path("tables") / "shift_folds.csv", index=False)
    return df


# --------------------------------------------------------------------------- 4. post-hoc ensemble
def run_ensemble(X, y, groups, splits, blocks):
    """EXPLORATORY, chosen after seeing the corruption results: HOG+colour SVM fails under noise,
    the small CNN fails under fog. Average their probabilities (equal weights, nothing tuned).
    Reported separately from the pre-planned benchmark."""
    from .benchmark import outer_splits as _os
    rows = []
    conds = [("clean", 0)] + [(c, s) for c in CORRUPTIONS for s in SEV]
    cblocks = {cs: (blocks if cs[0] == "clean" else corrupted_blocks(X, *cs)) for cs in conds}
    Xf = assemble(blocks, "handcrafted")
    for s, k, tr, te in splits:
        svm = fit_fold("svm_rbf", "handcrafted", Xf, y, tr, s, k)
        cnn = load_cnn(s, k)
        for cs in conds:
            Xi = X[te] if cs[0] == "clean" else corrupt(X[te], *cs)
            p = 0.5 * proba_full(svm, assemble(cblocks[cs], "handcrafted")[te]) + 0.5 * cnn.predict_proba(Xi)
            rows.append(dict(model="ensemble_svm_cnn", features="hog+pixels", corruption=cs[0], severity=cs[1],
                             fold=k, **metrics(y[te], p)))
        print(f"  ensemble fold {k} done", flush=True)
    pd.DataFrame(rows).to_csv(path("tables") / "ensemble_robustness_folds.csv", index=False)

    # clean benchmark protocol (10 folds) from the cached out-of-fold probabilities: no retraining
    cache = path("models") / "bench_cache"
    p_svm, p_cnn = np.load(cache / "svm_rbf__handcrafted_proba.npy"), np.load(cache / "small_cnn__image_proba.npy")
    bench = []
    for s, k, tr, te in _os(y, groups, CFG):
        r = CFG["cv"]["repeat_seeds"].index(s)
        for name, p in [("Small CNN", p_cnn[r, te]), ("SVM [HOG+color]", p_svm[r, te]),
                        ("Ensemble SVM+CNN", 0.5 * p_cnn[r, te] + 0.5 * p_svm[r, te])]:
            bench.append(dict(model=name, seed=s, fold=k, **metrics(y[te], p)))
    b = pd.DataFrame(bench)
    cols = ["macro_f1", "accuracy", "ece", "recall_pedestrian", "recall_cyclist", "recall_stop",
            "recall_traffic_light_red", "recall_children_crossing"]
    g = b.groupby("model")[cols]
    t = g.mean().round(3).astype(str) + " ± " + g.std().round(3).astype(str)
    from scipy.stats import wilcoxon
    piv = b.pivot_table(index=["seed", "fold"], columns="model", values="macro_f1")
    d = piv["Ensemble SVM+CNN"] - piv["Small CNN"]
    note = (f"Paired Wilcoxon, ensemble vs small CNN on macro-F1 (10 folds, unadjusted, exploratory): "
            f"p = {wilcoxon(d).pvalue:.3g}, mean difference = {d.mean():+.3f}.")
    nl = chr(10)
    (path("tables") / "ensemble_clean.md").write_text(encoding="utf-8", data=nl.join([
        "Post-hoc ensemble on the benchmark folds (cached out-of-fold probabilities).", "",
        t.to_markdown(), "", note, ""]))
    print(t.to_markdown()); print(note)


# --------------------------------------------------------------------------- summary + figures
def lab(m, fs):
    return f"{PRETTY[m]} [{FEAT_PRETTY[fs]}]"


def summarize():
    tables, figs = path("tables"), path("figures")
    sns.set_theme(style="whitegrid", font_scale=0.9)
    df = pd.read_csv(tables / "robustness_folds.csv")
    if (tables / "ensemble_robustness_folds.csv").exists():   # post-hoc, labelled as such
        df = pd.concat([df, pd.read_csv(tables / "ensemble_robustness_folds.csv")], ignore_index=True)
    df["label"] = [lab(m, f) for m, f in zip(df.model, df.features)]
    df["safety_recall"] = df[[f"recall_{c}" for c in SAFETY_CLASSES]].mean(1)

    # ---- ranking table
    clean = df[df.corruption == "clean"].groupby("label")[["macro_f1", "safety_recall"]].mean()
    cor = df[df.corruption != "clean"]
    per_cond = cor.groupby(["label", "corruption", "severity"])[["macro_f1", "safety_recall"]].mean()
    rank = pd.DataFrame({
        "clean_macro_f1": clean.macro_f1,
        "corrupted_macro_f1_mean": per_cond.groupby("label").macro_f1.mean(),
        "corrupted_macro_f1_worst": per_cond.groupby("label").macro_f1.min(),
        "clean_safety_recall": clean.safety_recall,
        "corrupted_safety_recall_mean": per_cond.groupby("label").safety_recall.mean(),
        "corrupted_pedestrian_recall_mean": cor.groupby("label").recall_pedestrian.mean(),
    })
    rank["relative_robustness"] = rank.corrupted_macro_f1_mean / rank.clean_macro_f1
    rank = rank.sort_values("corrupted_macro_f1_mean", ascending=False)
    rank.insert(0, "rank", range(1, len(rank) + 1))
    rank.index.name = "Model [features]"
    rank.to_csv(tables / "robustness_ranking.csv")
    (tables / "robustness_ranking.md").write_text(encoding="utf-8", data=
        "Mean over 5 test folds (repeat 0) and over 5 corruptions x 3 severities. "
        "Safety recall = mean recall of pedestrian, cyclist, stop, red light, children crossing.\n\n"
        + rank.round(3).to_markdown())
    print(rank.round(3).to_markdown())

    # per corruption x severity table (macro-F1)
    pc = df.groupby(["label", "corruption", "severity"]).macro_f1.mean().unstack(["corruption", "severity"])
    pc = pc.loc[rank.index]
    pc.to_csv(tables / "robustness_by_condition.csv")

    # ---- degradation curves
    for metric, fname, ttl in [("macro_f1", "robust_degradation_f1.png", "macro-F1"),
                               ("recall_pedestrian", "robust_degradation_pedestrian.png", "pedestrian recall")]:
        fig, axes = plt.subplots(1, 5, figsize=(20, 4.8), sharey=True)
        labels = list(rank.index)
        pal = dict(zip(sorted({l.split(" [")[0] for l in labels}), sns.color_palette("tab10")))
        for ax, c in zip(axes, CORRUPTIONS):
            for l in labels:
                d = df[(df.label == l) & ((df.corruption == c) | (df.corruption == "clean"))]
                g = d.groupby("severity")[metric]
                mu, sd = g.mean(), g.std()
                base = l.split(" [")[0]
                ls = "-" if "HOG" in l else "--" if "ResNet" in l else ":"
                ax.errorbar(mu.index, mu.values, yerr=sd.values, ls=ls, marker="o", ms=3, capsize=2,
                            color=pal[base], label=l)
            ax.set(title=c.replace("_", " "), xlabel="severity (0 = clean)", xticks=[0, 1, 2, 3])
        axes[0].set_ylabel(ttl)
        axes[-1].legend(fontsize=7, bbox_to_anchor=(1.02, 1), loc="upper left")
        fig.suptitle(f"Degradation curves: {ttl} vs corruption severity (solid HOG+color, dashed ResNet18, dotted CNN)")
        fig.tight_layout()
        fig.savefig(figs / fname, dpi=150, bbox_inches="tight")
        plt.close(fig)

    # ---- ablation (skipped until `--part ablation` has run)
    if not (tables / "ablation_folds.csv").exists():
        print("ablation results not found yet; skipping ablation summary")
        return _shift_summary(tables, figs, rank)
    ab = pd.read_csv(tables / "ablation_folds.csv")
    ab["cond"] = np.where(ab.corruption == "clean", "clean", "corrupted (mean)")
    t = ab.groupby(["features", "model", "cond"]).macro_f1.mean().unstack("cond")
    t["clean_std"] = ab[ab.corruption == "clean"].groupby(["features", "model"]).macro_f1.std()
    t.to_csv(tables / "ablation_summary.csv")
    (tables / "ablation_summary.md").write_text(encoding="utf-8", data=t.round(3).to_markdown())
    by_c = ab.groupby(["features", "corruption"]).macro_f1.mean().unstack("corruption")
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    t2 = ab[ab.corruption == "clean"].copy()
    t2["features"] = t2.features.map(FEAT_PRETTY)
    sns.barplot(data=t2, x="features", y="macro_f1", hue="model", ax=axes[0],
                order=["HOG only", "color only", "HOG+color", "ResNet18 emb."], errorbar="sd")
    axes[0].set(title="Feature ablation (clean test folds)", ylabel="macro-F1", xlabel="")
    by_c.index = by_c.index.map(FEAT_PRETTY)
    sns.heatmap(by_c[["clean"] + list(CORRUPTIONS)], annot=True, fmt=".2f", cmap="RdYlGn", vmin=0.2, vmax=1,
                ax=axes[1])
    axes[1].set(title="Feature ablation under corruption (mean of 3 models, 3 severities)", ylabel="")
    fig.tight_layout()
    fig.savefig(figs / "robust_feature_ablation.png", dpi=150)
    plt.close(fig)

    _shift_summary(tables, figs, rank)


def _shift_summary(tables, figs, rank):
    # ---- distribution shift (skipped until `--part shift` has run)
    if not (tables / "shift_folds.csv").exists():
        print("shift results not found yet; skipping shift summary")
        return
    sh = pd.read_csv(tables / "shift_folds.csv")
    sh["label"] = [lab(m, f) for m, f in zip(sh.model, sh.features)]
    st = sh.groupby(["experiment", "condition", "label"])[["accuracy", "macro_f1"]].agg(["mean", "std"])
    st.to_csv(tables / "shift_summary.csv")
    piv = sh.groupby(["label", "experiment", "condition"]).macro_f1.mean().unstack(["experiment", "condition"])
    (tables / "shift_summary.md").write_text(encoding="utf-8", data="Macro-F1 (mean over 5 folds) under real distribution shifts.\n\n"
                                             + piv.round(3).to_markdown())
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), sharey=True)
    for ax, e in zip(axes, ["occlusion", "distance", "collection"]):
        d = sh[sh.experiment == e]
        sns.barplot(data=d, y="label", x="macro_f1", hue="condition", ax=ax, errorbar="sd",
                    order=list(rank.index))
        ax.set(title=f"shift: {e}", xlabel="macro-F1", ylabel="")
        ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(figs / "robust_distribution_shift.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def corruption_examples(X, y):
    rng = np.random.default_rng(0)
    idx = [rng.choice(np.where(y == CLASSES.index(c))[0]) for c in ["pedestrian", "stop", "traffic_light_red"]]
    fig, axes = plt.subplots(len(idx) * len(CORRUPTIONS), 4, figsize=(6, 1.6 * len(idx) * len(CORRUPTIONS)))
    r = 0
    for c in CORRUPTIONS:
        for i in idx:
            axes[r, 0].imshow(X[i])
            for s in SEV:
                axes[r, s].imshow(corrupt(X[i:i + 1], c, s)[0])
            axes[r, 0].set_ylabel(c, fontsize=7)
            r += 1
    for a in axes.ravel():
        a.set_xticks([]), a.set_yticks([])
    for s, t in enumerate(["clean", "sev 1", "sev 2", "sev 3"]):
        axes[0, s].set_title(t, fontsize=8)
    fig.tight_layout()
    fig.savefig(path("figures") / "robust_corruption_examples.png", dpi=130)
    plt.close(fig)


def main(part=None):
    set_seed()
    X, y, groups, meta = load_data()
    splits = [sp for sp in outer_splits(y, groups, CFG) if sp[0] == CFG["cv"]["repeat_seeds"][0]]
    blocks = load_blocks()
    if part in (None, "corruptions"):
        corruption_examples(X, y)
        run_corruptions(X, y, groups, splits, blocks)
    if part in (None, "ablation"):
        run_ablation(X, y, groups, splits, blocks)
    if part in (None, "shift"):
        run_shift(X, y, groups, meta, splits, blocks)
    if part == "ensemble":
        run_ensemble(X, y, groups, splits, blocks)
    summarize()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["corruptions", "ablation", "shift", "ensemble", "summary"])
    a = ap.parse_args()
    if a.part == "summary":
        summarize()
    else:
        main(a.part)
