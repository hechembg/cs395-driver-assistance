"""Download and extract the three public datasets used by the project.

No credentials are needed: all files come from public, direct links.
  * GTSRB training set (sid.erda.dk, official mirror)  ~187 MB
  * GTSDB full images   (sid.erda.dk, official mirror)  ~1.66 GB
  * Udacity Self-Driving-Car "Dataset 2" (Autti, MIT)   ~3.55 GB

Downloads are resumable (HTTP Range) and verified by size.

Usage:  python data/download_data.py [--only gtsrb gtsdb udacity]
"""
from __future__ import annotations

import argparse
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
RAW = ROOT / CFG["paths"]["raw"]


def download(url: str, dest: Path, size: int) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    have = dest.stat().st_size if dest.exists() else 0
    if have == size:
        print(f"[ok] {dest.name} already downloaded")
        return
    if have > size:
        dest.unlink()
        have = 0
    req = urllib.request.Request(url, headers={"User-Agent": "cs395-dataset-downloader"})
    if have:
        req.add_header("Range", f"bytes={have}-")
        print(f"[resume] {dest.name} from {have/1e6:.0f} MB")
    with urllib.request.urlopen(req, timeout=60) as r, open(dest, "ab" if have else "wb") as f:
        done, last = have, -1
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            pct = int(100 * done / size)
            if pct % 5 == 0 and pct != last:
                print(f"  {dest.name}: {pct}% ({done/1e6:.0f}/{size/1e6:.0f} MB)", flush=True)
                last = pct
    got = dest.stat().st_size
    if got != size:
        sys.exit(f"[error] {dest.name}: expected {size} bytes, got {got}. Re-run to resume.")
    print(f"[done] {dest.name}")


def extract(archive: Path, out: Path) -> None:
    marker = out / ".extracted"
    if marker.exists():
        print(f"[ok] {archive.name} already extracted")
        return
    out.mkdir(parents=True, exist_ok=True)
    print(f"[extract] {archive.name} -> {out}")
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z:
            for m in z.infolist():
                p = (out / m.filename).resolve()
                if not str(p).startswith(str(out.resolve())):
                    raise RuntimeError(f"unsafe path in zip: {m.filename}")
            z.extractall(out)
    else:
        # The Udacity archive also contains a stray Python virtualenv (.env/) with symlinks
        # pointing outside the archive: keep only regular image / annotation files.
        def wanted(m):
            return m.isfile() and "/.env/" not in m.name and m.name.lower().endswith((".jpg", ".csv"))
        with tarfile.open(archive) as t:
            t.extractall(out, members=(m for m in t if wanted(m)), filter="data")
    marker.write_text(encoding="utf-8", data="ok")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=["gtsrb", "gtsdb", "udacity"])
    args = ap.parse_args()
    for name in args.only:
        d = CFG["downloads"][name]
        archive = RAW / "archives" / d["file"]
        download(d["url"], archive, d["size"])
        extract(archive, RAW / name)


if __name__ == "__main__":
    main()
