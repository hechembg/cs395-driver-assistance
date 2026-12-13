"""Shared constants, config loading and the global seed policy."""
from __future__ import annotations

import os
import random
import sys
from pathlib import Path

import numpy as np
import yaml

# Windows consoles default to cp1252; tables contain ±, ≥, – ... so force UTF-8 output.
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))

# Fixed class order (index = label id).
CLASSES = [
    "background",
    "car",
    "truck",
    "pedestrian",
    "cyclist",
    "traffic_light_red",
    "traffic_light_green",
    "stop",
    "yield",
    "no_entry",
    "speed_limit_30",
    "speed_limit_50",
    "children_crossing",
]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}

# Classes whose recall is reported separately (missing them is costly).
SAFETY_CLASSES = ["pedestrian", "cyclist", "stop", "traffic_light_red", "children_crossing"]


def path(key: str) -> Path:
    p = ROOT / CFG["paths"][key]
    p.mkdir(parents=True, exist_ok=True)
    return p


def set_seed(seed: int | None = None) -> int:
    """One global seed policy: python, numpy and torch (sklearn gets random_state explicitly)."""
    seed = CFG["seed"] if seed is None else seed
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass
    return seed


def quick_cfg(quick: bool) -> dict:
    """Return the config, overridden by the `quick` block for smoke runs."""
    cfg = {k: (v.copy() if isinstance(v, dict) else v) for k, v in CFG.items()}
    if quick:
        q = CFG["quick"]
        cfg["data"]["max_per_class"] = q["max_per_class"]
        cfg["cv"]["repeat_seeds"] = q["repeat_seeds"]
        cfg["cv"]["n_iter"] = q["n_iter"]
        cfg["cnn"]["epochs"] = q["cnn_epochs"]
    return cfg
