"""Two feature representations computed from the same 64x64 RGB crops.

(a) handcrafted: HOG on the grey image (shape) + HSV colour histograms and
    per-channel statistics (colour).  Blocks are kept separate for ablation.
(b) cnn: 512-d global-average-pooled embedding of a frozen ImageNet ResNet18.

Feature extraction is deterministic and has no fitted parameters, so it can be
computed once for the whole dataset without leakage. Everything that *is*
fitted (scaler, PCA, SMOTE) lives inside the model pipelines (see models.py).

Usage: python -m src.features [--quick]
"""
from __future__ import annotations

import argparse
import time

import numpy as np
from joblib import Parallel, delayed
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import hog

from .common import CFG, path, set_seed

F = CFG["features"]


# --------------------------------------------------------------------------- handcrafted
def _hog_one(img: np.ndarray) -> np.ndarray:
    return hog(rgb2gray(img), orientations=F["hog_orientations"],
               pixels_per_cell=(F["hog_pixels_per_cell"],) * 2,
               cells_per_block=(F["hog_cells_per_block"],) * 2,
               block_norm="L2-Hys", feature_vector=True).astype(np.float32)


def _color_one(img: np.ndarray) -> np.ndarray:
    hsv = rgb2hsv(img)
    b = F["color_bins"]
    hists = [np.histogram(hsv[..., c], bins=b, range=(0, 1))[0] for c in range(3)]
    hists = np.concatenate(hists).astype(np.float32) / (img.shape[0] * img.shape[1])
    rgb = img.reshape(-1, 3).astype(np.float32) / 255
    stats = np.concatenate([rgb.mean(0), rgb.std(0), [hsv[..., 2].mean(), hsv[..., 2].std()]])
    return np.concatenate([hists, stats]).astype(np.float32)


def handcrafted(X: np.ndarray, n_jobs: int = -1) -> dict[str, np.ndarray]:
    def one(img):
        return _hog_one(img), _color_one(img)
    out = Parallel(n_jobs=n_jobs, batch_size=256)(delayed(one)(x) for x in X)
    return {"hog": np.stack([o[0] for o in out]), "color": np.stack([o[1] for o in out])}


# --------------------------------------------------------------------------- CNN embeddings
_RESNET = None


def _resnet():
    global _RESNET
    if _RESNET is None:
        import torch
        from torchvision.models import ResNet18_Weights, resnet18
        m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        m.fc = torch.nn.Identity()
        _RESNET = m.eval()
    return _RESNET


def cnn_embed(X: np.ndarray, batch: int = 128) -> np.ndarray:
    import torch
    import torch.nn.functional as Fn
    torch.set_num_threads(max(1, __import__("os").cpu_count() // 2))
    m = _resnet()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    out = []
    with torch.inference_mode():
        for i in range(0, len(X), batch):
            t = torch.from_numpy(X[i:i + batch]).permute(0, 3, 1, 2).float() / 255
            t = Fn.interpolate(t, size=F["cnn_input"], mode="bilinear", align_corners=False)
            out.append(m((t - mean) / std).numpy())
    return np.concatenate(out).astype(np.float32)


# --------------------------------------------------------------------------- feature sets
FEATURE_SETS = {               # name -> blocks it concatenates
    "handcrafted": ["hog", "color"],
    "cnn": ["cnn"],
    "hog_only": ["hog"],        # ablation
    "color_only": ["color"],    # ablation
}


def compute_all(X: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Return the feature blocks and extraction time (ms / image) per block."""
    blocks, ms = {}, {}
    t = time.perf_counter()
    blocks.update(handcrafted(X))
    ms["handcrafted"] = 1000 * (time.perf_counter() - t) / len(X)
    t = time.perf_counter()
    blocks["cnn"] = cnn_embed(X)
    ms["cnn"] = 1000 * (time.perf_counter() - t) / len(X)
    return blocks, ms


def assemble(blocks: dict[str, np.ndarray], feature_set: str) -> np.ndarray:
    return np.concatenate([blocks[b] for b in FEATURE_SETS[feature_set]], axis=1)


def load_blocks(quick: bool = False) -> dict[str, np.ndarray]:
    d = np.load(path("processed") / ("features_quick.npz" if quick else "features.npz"))
    return {k: d[k] for k in d.files}


def main(quick: bool = False) -> None:
    set_seed()
    proc = path("processed")
    d = np.load(proc / ("crops_quick.npz" if quick else "crops.npz"))
    blocks, ms = compute_all(d["X"])
    np.savez_compressed(proc / ("features_quick.npz" if quick else "features.npz"), **blocks)
    import json
    (path("tables") / "feature_extraction_ms.json").write_text(encoding="utf-8", data=json.dumps(ms, indent=2))
    for k, v in blocks.items():
        print(f"{k:6s} {v.shape}")
    print("extraction ms/image:", {k: round(v, 2) for k, v in ms.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    main(ap.parse_args().quick)
