"""Shared helpers for the numbered pipeline scripts."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
from matter.config import load_config, work_dir  # noqa: E402


def parser(desc: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--config", default=str(ROOT / "configs/default.yaml"))
    p.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. paths.videos=/data/v")
    return p


def setup(p: argparse.ArgumentParser):
    a = p.parse_args()
    cfg = load_config(a.config, a.set)
    return a, cfg


def videos(cfg) -> pd.DataFrame:
    """Video table with subset and split (output of 02_labels_and_splits.py)."""
    f = work_dir(cfg) / "videos.pkl"
    if not f.exists():
        sys.exit(f"{f} not found: run scripts/02_labels_and_splits.py first")
    return pd.read_pickle(f)


def series_path(cfg, video_id: str) -> Path:
    return work_dir(cfg, "series") / f"{video_id}.pkl"


def load_all_series(cfg, ids) -> dict:
    from matter.pipeline import load
    out = {}
    for v in ids:
        f = series_path(cfg, v)
        if f.exists():
            out[v] = load(f)
    return out


def dev_filenames(cfg) -> set:
    names = set()
    for lst in cfg["data"].get("dev_video_lists") or []:
        f = Path(lst) if Path(lst).is_absolute() else ROOT / lst
        if f.exists():
            names |= {l.strip().replace(".mp4", "") for l in f.read_text().splitlines() if l.strip()}
    return names
