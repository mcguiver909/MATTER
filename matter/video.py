"""Video decoding helpers (OpenCV)."""
from __future__ import annotations
from pathlib import Path
import numpy as np


def read_frames(path: str | Path, fps: float | None = None, max_side: int | None = None):
    """Return (frames uint8 [T,H,W,3] RGB, times [T] in s, native_fps).

    fps=None keeps every frame; otherwise frames are sampled at the nearest native index.
    """
    import cv2
    cap = cv2.VideoCapture(str(path))
    native = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps is None or fps >= native:
        keep = np.arange(n)
    else:
        keep = np.unique(np.round(np.arange(0, n / native, 1.0 / fps) * native).astype(int))
        keep = keep[keep < n]
    want = set(keep.tolist())
    frames, idx = [], []
    i = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if i in want:
            fr = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            if max_side and max(fr.shape[:2]) > max_side:
                s = max_side / max(fr.shape[:2])
                fr = cv2.resize(fr, (int(fr.shape[1] * s), int(fr.shape[0] * s)), interpolation=cv2.INTER_AREA)
            frames.append(fr)
            idx.append(i)
        i += 1
    cap.release()
    idx = np.asarray(idx)
    return (np.stack(frames) if frames else np.zeros((0, 1, 1, 3), np.uint8)), idx / native, native, idx


def pack_masks(masks: np.ndarray) -> dict:
    """Bit-pack boolean masks [N,H,W] for compact npz storage."""
    return dict(bits=np.packbits(masks.astype(bool), axis=-1), shape=np.asarray(masks.shape))


def unpack_masks(d: dict) -> np.ndarray:
    shape = tuple(int(x) for x in d["shape"])
    return np.unpackbits(d["bits"], axis=-1, count=shape[-1]).astype(bool).reshape(shape)
