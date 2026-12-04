"""Physion-Eval index: one row per video with scene id, generator, view and file info."""
from __future__ import annotations
import json
import re
from pathlib import Path

import pandas as pd

# File names look like  <scene>_processed_<s|v|k|h|w>  or  <scene>_i2v_a14b_processed_w  or  <scene>_i2v_a14b
_SUFFIX = re.compile(r"(_i2v_a14b)?(_processed_[a-z])?$")
EGO = re.compile(r"^P\d\d_")


def scene_id(filename: str) -> str:
    """Source scene shared by all generators that rendered the same prompt/first frame."""
    stem = Path(filename).name
    if stem.endswith(".mp4"):
        stem = stem[:-4]
    return _SUFFIX.sub("", stem)


def view_of(filename: str) -> str:
    return "ego" if EGO.match(Path(filename).name) else "exo"


def reasoning_text(v) -> str:
    return " ".join(map(str, v)) if isinstance(v, list) else ("" if v is None else str(v))


def load_metadata(path: str | Path) -> pd.DataFrame:
    rows = json.load(open(path, encoding="utf-8"))
    df = pd.DataFrame(rows)
    df["reasoning"] = df["reasoning"].map(reasoning_text)
    df["scene"] = df["filename"].map(scene_id)
    df["view"] = df["filename"].map(view_of)
    df = df.rename(columns={"id": "video_id", "Glitch_Category": "glitch_category",
                            "glitch_severity": "severity"})
    return df


def attach_paths(df: pd.DataFrame, video_dir: str | Path) -> pd.DataFrame:
    video_dir = Path(video_dir)
    files = {p.stem: p for p in video_dir.rglob("*.mp4") if not p.name.startswith("._")}
    df = df.copy()
    df["video_path"] = df["filename"].map(lambda f: str(files.get(f, "")))
    df["exists"] = df["video_path"] != ""
    return df


def probe_video(path: str | Path) -> dict:
    """Frame count, fps, size and duration with OpenCV (no ffprobe dependency)."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return dict(fps=float("nan"), n_frames=0, width=0, height=0, duration=float("nan"))
    fps = cap.get(cv2.CAP_PROP_FPS) or float("nan")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return dict(fps=fps, n_frames=n, width=w, height=h, duration=n / fps if fps == fps and fps > 0 else float("nan"))
