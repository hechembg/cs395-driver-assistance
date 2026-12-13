"""Driver-assistance demo: crop(s) -> class, confidence, threat level, action.

  python -m src.demo --train                      # fit the final model on all data
  python -m src.demo --image path/to/crop.png     # one crop
  python -m src.demo --scene road.jpg --boxes "x1,y1,x2,y2;x1,y1,x2,y2"
  python -m src.demo --examples                   # gallery on crops never used for training

The final model is the benchmark winner (read from results/tables/benchmark_summary.csv),
tuned with the same group-aware RandomizedSearchCV on the full dataset.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from .common import CFG, CLASSES, ROOT, path, set_seed
from .data import square_crop
from .decision_rules import LEVELS, decide, scene_action
from .features import assemble, cnn_embed, handcrafted

MODEL_FILE = "final_model.joblib"
COLORS = {"HIGH": "#e74c3c", "MEDIUM": "#f39c12", "LOW": "#3498db", "NONE": "#27ae60"}


def best_classical():
    """Best classical (feature-based) model from the benchmark table."""
    s = pd.read_csv(path("tables") / "benchmark_summary.csv", index_col=0)
    s = s[~s.index.str.contains("Majority|baseline|raw pixels")]
    lab = s["macro_f1_mean"].idxmax()
    from .benchmark import FEAT_PRETTY
    from .models import PRETTY
    name = {v: k for k, v in PRETTY.items()}[lab.split(" [")[0]]
    fs = {v: k for k, v in FEAT_PRETTY.items()}[lab.split(" [")[1].rstrip("]")]
    return name, fs, lab


def train_final():
    from sklearn.model_selection import RandomizedSearchCV

    from .benchmark import inner_cv, load_data
    from .features import load_blocks
    from .models import finalize, make_model
    set_seed()
    name, fs, lab = best_classical()
    X, y, groups, _ = load_data()
    Xf = assemble(load_blocks(), fs)
    est, dist = make_model(name, CFG["seed"])
    if dist:
        srch = RandomizedSearchCV(est, dist, n_iter=CFG["cv"]["n_iter"], scoring="f1_macro", n_jobs=-1,
                                  cv=inner_cv(y, groups, CFG["seed"], CFG["cv"]["inner_splits"]),
                                  random_state=CFG["seed"], refit=False).fit(Xf, y)
        est.set_params(**srch.best_params_)
    est = finalize(name, est).fit(Xf, y)
    joblib.dump({"model": est, "name": name, "features": fs, "label": lab}, path("models") / MODEL_FILE)
    print(f"final model: {lab}  -> results/models/{MODEL_FILE}")


def load_final():
    f = path("models") / MODEL_FILE
    if not f.exists():
        train_final()
    return joblib.load(f)


def predict_crops(bundle, crops: np.ndarray) -> np.ndarray:
    blocks = handcrafted(crops, n_jobs=1) if bundle["features"] != "cnn" else {}
    if bundle["features"] == "cnn":
        blocks["cnn"] = cnn_embed(crops)
    p = bundle["model"].predict_proba(assemble(blocks, bundle["features"]))
    full = np.zeros((len(crops), len(CLASSES)))
    full[:, bundle["model"].classes_] = p
    return full


def to_crop(img: Image.Image, box=None) -> np.ndarray:
    size = CFG["data"]["crop_size"]
    img = img.convert("RGB")
    if box is None:
        return np.asarray(img.resize((size, size), Image.BICUBIC))
    return square_crop(img, box, size)


def report(decisions, title=""):
    if title:
        print(title)
    for i, d in enumerate(decisions):
        print(f"  [{i}] {d.predicted:20s} conf={d.confidence:.2f}  threat={d.threat:6s}  -> {d.action}"
              f"   ({d.reason})")
    if len(decisions) > 1:
        d = scene_action(decisions)
        print(f"  SCENE ACTION: {d.action}  (threat {d.threat}, from a {d.predicted})")


def run_image(file):
    bundle = load_final()
    t = time.perf_counter()
    p = predict_crops(bundle, to_crop(Image.open(file))[None])
    report([decide(p[0])], f"{file}  ({bundle['label']}, {1000 * (time.perf_counter() - t):.0f} ms)")


def run_scene(file, boxes, out=None):
    bundle = load_final()
    img = Image.open(file).convert("RGB")
    bxs = [tuple(int(v) for v in b.split(",")) for b in boxes.split(";") if b.strip()]
    crops = np.stack([to_crop(img, b) for b in bxs])
    decs = [decide(p) for p in predict_crops(bundle, crops)]
    report(decs, f"{file}: {len(bxs)} regions")
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.imshow(img)
    for b, d in zip(bxs, decs):
        ax.add_patch(patches.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False,
                                       color=COLORS[d.threat], lw=2))
        ax.text(b[0], b[1] - 4, f"{d.predicted} {d.confidence:.2f}\n{d.action}", color="white", fontsize=7,
                bbox=dict(facecolor=COLORS[d.threat], alpha=0.85, pad=1))
    s = scene_action(decs)
    ax.set_title(f"Scene action: {s.action}  [{s.threat}]", color=COLORS[s.threat])
    ax.axis("off")
    out = out or path("figures") / "demo_scene.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out}")


def run_examples():
    """Gallery on crops that were never used for training (GTSDB scene signs + occluded Udacity
    objects), clean and at night (low light severity 3), to show the cautious fallback."""
    from .robustness import corrupt
    bundle = load_final()
    proc = path("processed")
    rng = np.random.default_rng(CFG["seed"])
    occ, sg = np.load(proc / "shift_occluded.npz"), np.load(proc / "shift_gtsdb_signs.npz")
    picks = []
    for d, classes in [(occ, ["pedestrian", "cyclist", "car", "truck", "traffic_light_red", "traffic_light_green"]),
                       (sg, ["stop", "yield", "speed_limit_30", "no_entry"])]:
        for c in classes:
            idx = np.where(d["y"] == CLASSES.index(c))[0]
            if len(idx):
                i = rng.choice(idx)
                picks.append((d["X"][i], c))
    X = np.stack([p[0] for p in picks])
    rows = [("clean", X), ("night (low light, sev. 3)", corrupt(X, "low_light", 3))]
    fig, axes = plt.subplots(2, len(picks), figsize=(len(picks) * 1.9, 5.4))
    log = []
    for r, (cond, Xc) in enumerate(rows):
        for j, (p, (_, true)) in enumerate(zip(predict_crops(bundle, Xc), picks)):
            d = decide(p)
            ax = axes[r, j]
            ax.imshow(Xc[j])
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color(COLORS[d.threat]), s.set_linewidth(4)
            ax.set_title(f"true: {true}\npred: {d.predicted} ({d.confidence:.2f})", fontsize=6)
            ax.set_xlabel(f"{d.threat}\n{d.action}", fontsize=6, color=COLORS[d.threat])
            log.append(dict(condition=cond, true=true, **d.__dict__))
        axes[r, 0].set_ylabel(cond, fontsize=8)
    fig.suptitle(f"Decision layer on unseen crops — {bundle['label']} (frame colour = threat level)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path("figures") / "demo_examples.png", dpi=150)
    plt.close(fig)
    pd.DataFrame(log).to_csv(path("tables") / "demo_examples.csv", index=False)
    print(pd.DataFrame(log)[["condition", "true", "predicted", "confidence", "threat", "action", "reason"]]
          .to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--image")
    ap.add_argument("--scene")
    ap.add_argument("--boxes", default="")
    ap.add_argument("--examples", action="store_true")
    a = ap.parse_args()
    if a.train:
        train_final()
    if a.image:
        run_image(a.image)
    if a.scene:
        run_scene(a.scene, a.boxes)
    if a.examples:
        run_examples()
