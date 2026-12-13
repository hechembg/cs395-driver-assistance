"""Build the merged 13-class crop dataset from GTSRB, GTSDB and Udacity (Autti).

Output (data/processed/):
  crops.npz            X (N,64,64,3) uint8, y (N,) int   -- main dataset
  meta.csv             one row per crop: class, source, group, box size, ...
  shift_occluded.npz   Udacity crops flagged `occluded` (distribution-shift test)
  shift_gtsdb_signs.npz German sign crops cut from GTSDB full scenes (shift test)

Every crop is a *square context crop*: a square centred on the box with side
1.1 x max(w, h), so the aspect ratio is kept and nothing is stretched.
Split groups: GTSRB = physical sign track (30 frames of one sign);
Udacity = 30 s drive chunk (frames come at 2 Hz, so neighbours are near-duplicates);
GTSDB = source image.

Usage: python -m src.data [--quick]
"""
from __future__ import annotations

import argparse
import shlex
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from .common import CFG, CLASS_TO_ID, CLASSES, ROOT, path, quick_cfg, set_seed

RAW = ROOT / CFG["paths"]["raw"]
UD_LABEL = {"car": "car", "truck": "truck", "pedestrian": "pedestrian", "biker": "cyclist"}
UD_LIGHT = {"Red": "traffic_light_red", "Green": "traffic_light_green"}


# --------------------------------------------------------------------------- helpers
def square_crop(img: Image.Image, box, size: int, margin: float = 1.1) -> np.ndarray:
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1) * margin
    sq = (int(round(cx - side / 2)), int(round(cy - side / 2)),
          int(round(cx + side / 2)), int(round(cy + side / 2)))
    # PIL pads outside the image with black; reflect-pad instead to avoid hard borders
    W, H = img.size
    pad = max(0, -sq[0], -sq[1], sq[2] - W, sq[3] - H)
    if pad:
        arr = np.pad(np.asarray(img), ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
        img = Image.fromarray(arr)
        sq = tuple(v + pad for v in sq)
    return np.asarray(img.crop(sq).resize((size, size), Image.BICUBIC), dtype=np.uint8)


def iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def spread_sample(df: pd.DataFrame, cap: int, rng: np.random.Generator) -> pd.DataFrame:
    """Subsample to `cap` rows, spreading picks evenly over groups (round-robin)."""
    if len(df) <= cap:
        return df
    per_group = [g.sample(frac=1, random_state=int(rng.integers(1 << 31))) for _, g in df.groupby("group")]
    rng.shuffle(per_group)
    picks, k = [], 0
    while len(picks) < cap:
        for g in per_group:
            if k < len(g):
                picks.append(g.index[k])
                if len(picks) == cap:
                    break
        k += 1
    return df.loc[picks]


# --------------------------------------------------------------------------- GTSRB
def gtsrb_rows() -> pd.DataFrame:
    rows = []
    base = RAW / "gtsrb" / "GTSRB" / "Training"
    for cid, name in CFG["data"]["gtsrb_classes"].items():
        d = base / f"{int(cid):05d}"
        gt = pd.read_csv(d / f"GT-{int(cid):05d}.csv", sep=";")
        for r in gt.itertuples():
            track = r.Filename.split("_")[0]
            rows.append(dict(cls=name, source="gtsrb", file=str(d / r.Filename),
                             group=f"gtsrb_{int(cid)}_{track}",
                             x1=0, y1=0, x2=r.Width, y2=r.Height,   # GTSRB images already have a ~10% border
                             box_w=r._6 - r._4, box_h=r._7 - r._5, occluded=0))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- Udacity (Autti)
def udacity_root() -> Path:
    hits = list((RAW / "udacity").rglob("labels.csv"))
    if not hits:
        raise FileNotFoundError("Udacity labels.csv not found; run data/download_data.py")
    return hits[0].parent


def udacity_annotations() -> pd.DataFrame:
    root = udacity_root()
    rows = []
    for line in (root / "labels.csv").read_text(encoding="utf-8").splitlines():
        p = shlex.split(line)
        if len(p) < 7:
            continue
        frame, x1, y1, x2, y2, occ, label = p[:7]
        attr = p[7] if len(p) > 7 else ""
        rows.append(dict(frame=frame, x1=int(x1), y1=int(y1), x2=int(x2), y2=int(y2),
                         occluded=int(occ), label=label, attr=attr))
    df = pd.DataFrame(rows)
    # drive chunks from the nanosecond timestamp in the file name
    ts = df["frame"].str.replace(".jpg", "", regex=False).astype(np.int64) / 1e9
    order = np.sort(ts.unique())
    drive = np.concatenate([[0], np.cumsum(np.diff(order) > 5.0)])   # >5 s gap = new drive
    start = pd.Series(order).groupby(drive).transform("min").to_numpy()
    chunk = drive * 10_000 + ((order - start) // CFG["data"]["udacity_chunk_seconds"]).astype(int)
    df["group"] = "ud_" + pd.Series(ts).map(dict(zip(order, chunk))).astype(str)
    df["file"] = df["frame"].map(lambda f: str(root / f))
    return df


def udacity_rows(ann: pd.DataFrame) -> pd.DataFrame:
    df = ann.copy()
    cls = df["label"].map(UD_LABEL)
    light = df["label"].eq("trafficLight")
    cls[light] = df.loc[light, "attr"].map(UD_LIGHT)
    df["cls"] = cls
    df = df.dropna(subset=["cls"])
    df["box_w"], df["box_h"] = df.x2 - df.x1, df.y2 - df.y1
    mn, mx = df[["box_w", "box_h"]].min(axis=1), df[["box_w", "box_h"]].max(axis=1)
    df = df[(mn >= 8) & (mx >= 20)]
    # drop duplicated boxes (same frame + class, IoU > 0.7) -- known issue in this dataset
    keep = []
    for _, g in df.groupby(["frame", "cls"]):
        kept = []
        for r in g.itertuples():
            b = (r.x1, r.y1, r.x2, r.y2)
            if all(iou(b, k) <= 0.7 for k in kept):
                kept.append(b)
                keep.append(r.Index)
    df = df.loc[keep]
    df["source"] = "udacity"
    return df[["cls", "source", "file", "group", "x1", "y1", "x2", "y2", "box_w", "box_h", "occluded"]]


# --------------------------------------------------------------------------- GTSDB
def gtsdb_annotations() -> pd.DataFrame:
    hits = list((RAW / "gtsdb").rglob("gt.txt"))
    if not hits:
        raise FileNotFoundError("GTSDB gt.txt not found; run data/download_data.py")
    root = hits[0].parent
    gt = pd.read_csv(hits[0], sep=";", header=None, names=["frame", "x1", "y1", "x2", "y2", "cid"])
    gt["file"] = gt["frame"].map(lambda f: str(root / f))
    imgs = sorted(p.name for p in root.glob("*.ppm"))
    return gt, root, imgs


# --------------------------------------------------------------------------- background
def sample_background(files_boxes: dict, n: int, source: str, groups: dict, rng) -> pd.DataFrame:
    """Random square patches that do not overlap any annotated box."""
    files = sorted(files_boxes)
    rows, tries = [], 0
    while len(rows) < n and tries < n * 50:
        tries += 1
        f = files[rng.integers(len(files))]
        if f not in _SIZE:
            _SIZE[f] = Image.open(f).size
        W, H = _SIZE[f]
        side = int(np.exp(rng.uniform(np.log(24), np.log(min(220, H // 3)))))
        x1 = int(rng.integers(0, W - side))
        y1 = int(rng.integers(int(0.15 * H), H - side))          # skip the top 15 % (mostly sky/hood-free)
        b = (x1, y1, x1 + side, y1 + side)
        if any(iou(b, o) > 0 or _inside(b, o) for o in files_boxes[f]):
            continue
        rows.append(dict(cls="background", source=source, file=f, group=groups[f],
                         x1=b[0], y1=b[1], x2=b[2], y2=b[3], box_w=side, box_h=side, occluded=0))
    return pd.DataFrame(rows)


_SIZE: dict = {}


def _inside(a, b) -> bool:
    return not (a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3])


# --------------------------------------------------------------------------- crop extraction
def extract(df: pd.DataFrame, size: int) -> np.ndarray:
    X = np.zeros((len(df), size, size, 3), np.uint8)
    df = df.reset_index(drop=True)
    for f, g in tqdm(df.groupby("file"), desc="crops", total=df["file"].nunique(), mininterval=15):
        img = Image.open(f).convert("RGB")
        for i, r in zip(g.index, g.itertuples()):
            if r.source == "gtsrb":
                X[i] = np.asarray(img.resize((size, size), Image.BICUBIC))
            else:
                X[i] = square_crop(img, (r.x1, r.y1, r.x2, r.y2), size)
    return X


def build(quick: bool = False) -> None:
    cfg = quick_cfg(quick)
    set_seed()
    rng = np.random.default_rng(CFG["seed"])
    cap, size = cfg["data"]["max_per_class"], cfg["data"]["crop_size"]
    out = path("processed")

    gtsrb = gtsrb_rows()
    ann = udacity_annotations()
    ud = udacity_rows(ann)
    gt, gtsdb_root, gtsdb_imgs = gtsdb_annotations()

    # background patches: avoid every annotated box (all labels, incl. occluded)
    ud_boxes = {f: list(zip(g.x1, g.y1, g.x2, g.y2)) for f, g in ann.groupby("file")}
    ud_groups = dict(zip(ann.file, ann.group))
    n_bg = cfg["data"]["background_per_source"] if not quick else cap // 2
    bg_ud = sample_background(ud_boxes, n_bg, "udacity", ud_groups, rng)
    db_files = [str(gtsdb_root / f) for f in gtsdb_imgs]
    db_boxes = {f: [] for f in db_files}
    for r in gt.itertuples():
        db_boxes[r.file].append((r.x1, r.y1, r.x2, r.y2))
    db_groups = {f: "gtsdb_" + Path(f).stem for f in db_files}
    bg_db = sample_background(db_boxes, n_bg, "gtsdb", db_groups, rng)

    pool = pd.concat([gtsrb, ud[ud.occluded == 0], bg_ud, bg_db], ignore_index=True)
    counts_before = pool["cls"].value_counts()
    parts = []
    for c in CLASSES:
        sub = pool[pool.cls == c]
        if c == "background":
            parts.append(sub)                       # already sized
        else:
            parts.append(spread_sample(sub, cap, rng))
    meta = pd.concat(parts, ignore_index=True)
    meta["y"] = meta["cls"].map(CLASS_TO_ID)
    meta["box_side"] = meta[["box_w", "box_h"]].max(axis=1)
    X = extract(meta, size)
    meta["brightness"] = X.mean(axis=(1, 2, 3))
    meta["orig_w"] = meta["x2"] - meta["x1"]
    meta["orig_h"] = meta["y2"] - meta["y1"]
    np.savez_compressed(out / ("crops_quick.npz" if quick else "crops.npz"), X=X, y=meta["y"].to_numpy())
    meta.to_csv(out / ("meta_quick.csv" if quick else "meta.csv"), index=False)

    # ---- shift sets (not used for training/tuning)
    occ = ud[ud.occluded == 1].reset_index(drop=True)
    occ = pd.concat([spread_sample(g, 300, rng) for _, g in occ.groupby("cls")], ignore_index=True)
    occ["y"] = occ["cls"].map(CLASS_TO_ID)
    np.savez_compressed(out / "shift_occluded.npz", X=extract(occ, size), y=occ["y"].to_numpy())
    occ.to_csv(out / "shift_occluded.csv", index=False)

    name = {int(k): v for k, v in CFG["data"]["gtsrb_classes"].items()}
    sg = gt[gt.cid.isin(name)].copy()
    sg["cls"], sg["source"], sg["occluded"] = sg.cid.map(name), "gtsdb", 0
    sg["group"] = "gtsdb_" + sg.frame.str.replace(".ppm", "", regex=False)
    sg = sg.reset_index(drop=True)
    sg["y"] = sg["cls"].map(CLASS_TO_ID)
    np.savez_compressed(out / "shift_gtsdb_signs.npz", X=extract(sg, size), y=sg["y"].to_numpy())
    sg.to_csv(out / "shift_gtsdb_signs.csv", index=False)

    summary = pd.DataFrame({"available": counts_before, "used": meta["cls"].value_counts()}).reindex(CLASSES)
    summary["groups_used"] = meta.groupby("cls")["group"].nunique()
    summary.to_csv(path("tables") / "dataset_summary.csv")
    print(summary.to_string())
    print(f"\nmain: {len(meta)} crops | occluded shift: {len(occ)} | GTSDB sign shift: {len(sg)}")
    print(sg["cls"].value_counts().to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    build(ap.parse_args().quick)
