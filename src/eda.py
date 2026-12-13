"""Exploratory data analysis figures.

Usage:
  python -m src.eda            # dataset figures (needs src.data)
  python -m src.eda --features # feature-space figures (needs src.features)
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

from .common import CFG, CLASSES, path
from .features import assemble, load_blocks

SRC_COL = {"gtsrb": "#c0392b", "udacity": "#2471a3", "gtsdb": "#7d3c98"}


def data_eda():
    proc, figs, tables = path("processed"), path("figures"), path("tables")
    d = np.load(proc / "crops.npz")
    X, y = d["X"], d["y"]
    meta = pd.read_csv(proc / "meta.csv")
    sns.set_theme(style="whitegrid", font_scale=0.9)

    # 1. class balance, coloured by source
    ct = meta.groupby(["cls", "source"]).size().unstack(fill_value=0).reindex(CLASSES)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ct.plot.bar(stacked=True, ax=ax, color=[SRC_COL[c] for c in ct.columns])
    ax.set(title=f"Class balance (N = {len(meta)}; imbalance ratio max/min = "
                 f"{ct.sum(axis=1).max() / ct.sum(axis=1).min():.2f})", xlabel="", ylabel="crops")
    for i, v in enumerate(ct.sum(axis=1)):
        ax.text(i, v + 5, str(v), ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(figs / "eda_class_balance.png", dpi=150)
    plt.close(fig)

    # 2. sample grid
    rng = np.random.default_rng(CFG["seed"])
    n = 10
    fig, axes = plt.subplots(len(CLASSES), n, figsize=(n * 0.95, len(CLASSES) * 1.0))
    for r, c in enumerate(CLASSES):
        idx = rng.choice(np.where(y == r)[0], n, replace=False)
        for j, i in enumerate(idx):
            axes[r, j].imshow(X[i])
            axes[r, j].axis("off")
        axes[r, 0].text(-8, 32, c, ha="right", va="center", fontsize=8)
    fig.suptitle("Random 64x64 crops per class", y=0.995)
    fig.tight_layout()
    fig.savefig(figs / "eda_sample_grid.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # 3. size + brightness distributions
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.boxplot(data=meta, y="cls", x="box_side", order=CLASSES, ax=axes[0], hue="source",
                palette=SRC_COL, fliersize=1, log_scale=True)
    axes[0].set(title="Original object size (longer box side, px, log scale)", ylabel="", xlabel="px")
    sns.violinplot(data=meta, y="cls", x="brightness", order=CLASSES, ax=axes[1], color="#f5b041",
                   inner="quartile", cut=0, density_norm="width")
    axes[1].set(title="Crop brightness (mean pixel value 0-255)", ylabel="", xlabel="mean intensity")
    fig.tight_layout()
    fig.savefig(figs / "eda_size_brightness.png", dpi=150)
    plt.close(fig)

    # 4. mean image per class
    fig, axes = plt.subplots(1, len(CLASSES), figsize=(len(CLASSES) * 1.3, 1.9))
    for r, c in enumerate(CLASSES):
        axes[r].imshow(X[y == r].mean(0).astype(np.uint8))
        axes[r].set_title(c.replace("_", "\n"), fontsize=7)
        axes[r].axis("off")
    fig.suptitle("Mean crop per class (shows centring / colour priors)")
    fig.tight_layout()
    fig.savefig(figs / "eda_mean_images.png", dpi=150)
    plt.close(fig)

    # 5. interpretable per-crop statistics + correlations
    Xf = X.reshape(len(X), -1, 3).astype(np.float32) / 255
    mx, mn = Xf.max(2), Xf.min(2)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
    gray = Xf.mean(2).reshape(len(X), 64, 64)
    gy, gx = np.gradient(gray, axis=(1, 2))
    stats = pd.DataFrame({
        "brightness": Xf.mean((1, 2)), "contrast": gray.reshape(len(X), -1).std(1),
        "mean_R": Xf[..., 0].mean(1), "mean_G": Xf[..., 1].mean(1), "mean_B": Xf[..., 2].mean(1),
        "redness": (Xf[..., 0] - Xf[..., 1:].mean(2)).mean(1), "saturation": sat.mean(1),
        "edge_density": (np.hypot(gx, gy) > 0.1).mean((1, 2)),
        "log_box_side": np.log(meta["box_side"].clip(1)), "aspect_w_h": meta["box_w"] / meta["box_h"].clip(1),
    })
    stats["cls"] = meta["cls"]
    stats.to_csv(tables / "eda_crop_stats.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw={"width_ratios": [1, 1.3]})
    sns.heatmap(stats.drop(columns="cls").corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0,
                ax=axes[0], annot_kws={"size": 7})
    axes[0].set(title="Correlation between interpretable crop features")
    cm = stats.groupby("cls").mean().reindex(CLASSES)
    sns.heatmap((cm - cm.mean()) / cm.std(), annot=cm.astype(float).map(lambda v: f"{v:.2f}"), fmt="",
                cmap="vlag", center=0,
                ax=axes[1], annot_kws={"size": 7})
    axes[1].set(title="Class means (colour = z-score across classes)", ylabel="")
    fig.tight_layout()
    fig.savefig(figs / "eda_feature_correlations.png", dpi=150)
    plt.close(fig)

    # 6. split groups
    gs = meta.groupby(["cls", "group"]).size().groupby("cls").agg(["count", "median", "max"]).reindex(CLASSES)
    gs.columns = ["n_groups", "median_crops_per_group", "max_crops_per_group"]
    gs.to_csv(tables / "eda_groups.csv")
    print(gs.to_string())
    print(meta.groupby("cls")[["box_side", "brightness"]].describe().round(1).to_string())


def feature_eda():
    figs = path("figures")
    meta = pd.read_csv(path("processed") / "meta.csv")
    y = meta["y"].to_numpy()
    blocks = load_blocks()
    sns.set_theme(style="white", font_scale=0.9)
    rng = np.random.default_rng(CFG["seed"])
    sub = rng.choice(len(y), min(3000, len(y)), replace=False)
    # semantic colours: red light = red, green light = green, signs in warm/purple tones
    pal = ["#7f7f7f", "#1f77b4", "#17becf", "#ff7f0e", "#bcbd22", "#d62728", "#2ca02c",
           "#8c1d40", "#9467bd", "#e377c2", "#8c564b", "#c49c94", "#393b79"]

    fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
    for fs, c in [("handcrafted", "#c0392b"), ("cnn", "#2471a3")]:
        Z = StandardScaler().fit_transform(assemble(blocks, fs))
        p = PCA(n_components=min(300, Z.shape[1]), random_state=0).fit(Z)
        axes[0].plot(np.cumsum(p.explained_variance_ratio_), color=c, label=f"{fs} ({Z.shape[1]} dims)")
    axes[0].axvline(CFG["features"]["pca_components"], ls="--", color="k", lw=1)
    axes[0].set(title="PCA cumulative explained variance\n(illustration only, fitted on all data; "
                      "models refit PCA per training fold)", xlabel="components", ylabel="explained variance")
    axes[0].legend()
    for ax, fs in zip(axes[1:], ["handcrafted", "cnn"]):
        Z = PCA(50, random_state=0).fit_transform(StandardScaler().fit_transform(assemble(blocks, fs)[sub]))
        E = TSNE(2, random_state=CFG["seed"], init="pca", perplexity=35).fit_transform(Z)
        for k, cname in enumerate(CLASSES):
            m = y[sub] == k
            ax.scatter(E[m, 0], E[m, 1], s=3, color=pal[k], label=cname)
        ax.set(title=f"t-SNE of {fs} features (3000 crops)", xticks=[], yticks=[])
    axes[2].legend(markerscale=4, fontsize=7, bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(figs / "features_pca_tsne.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # HOG visualisation for a few classes
    from skimage.color import rgb2gray
    from skimage.feature import hog
    X = np.load(path("processed") / "crops.npz")["X"]
    show = ["pedestrian", "cyclist", "car", "stop", "no_entry", "traffic_light_red"]
    fig, axes = plt.subplots(2, len(show), figsize=(len(show) * 1.8, 3.8))
    for j, c in enumerate(show):
        i = rng.choice(np.where(y == CLASSES.index(c))[0])
        _, vis = hog(rgb2gray(X[i]), orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
                     visualize=True)
        axes[0, j].imshow(X[i])
        axes[1, j].imshow(vis, cmap="magma")
        axes[0, j].set_title(c, fontsize=8)
        for a in axes[:, j]:
            a.axis("off")
    fig.suptitle("Crops and their HOG descriptors")
    fig.tight_layout()
    fig.savefig(figs / "features_hog_examples.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", action="store_true")
    if ap.parse_args().features:
        feature_eda()
    else:
        data_eda()
