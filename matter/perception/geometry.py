"""MoGe-3 per-frame metric point maps (microsoft/MoGe, `from moge.model.v3 import MoGeModel`).

Checked API: MoGeModel.from_pretrained(repo).infer(image[3,H,W] in [0,1], refine_steps=..., use_fp16=...)
returns dict with 'points' (H,W,3, OpenCV camera coords), 'depth', 'mask', 'intrinsics'.
Only sparse samples are stored (object/background pixels), not full maps.
"""
from __future__ import annotations
import time
import numpy as np


class MoGe3:
    def __init__(self, cfg: dict):
        import torch
        from moge.model.v3 import MoGeModel
        c = cfg["perception"]["moge"]
        self.torch = torch
        self.device = torch.device(cfg["perception"]["device"])
        self.model = MoGeModel.from_pretrained(c["repo"]).to(self.device).eval()
        self.refine_steps = int(c["refine_steps"])
        self.fp16 = bool(c["use_fp16"])

    def infer(self, frame_rgb: np.ndarray) -> dict:
        t = self.torch.tensor(frame_rgb, dtype=self.torch.float32, device=self.device).permute(2, 0, 1) / 255.0
        with self.torch.inference_mode():
            out = self.model.infer(t, refine_steps=self.refine_steps, use_fp16=self.fp16)
        return {k: v.float().cpu().numpy() for k, v in out.items() if hasattr(v, "cpu")}


def sample_points(points: np.ndarray, valid: np.ndarray, region: np.ndarray, n: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """Sample up to n pixels inside region & valid; return (pixel yx [n,2], 3D points [n,3])."""
    ys, xs = np.nonzero(region & valid)
    if len(ys) == 0:
        return np.zeros((0, 2), int), np.zeros((0, 3), np.float32)
    k = rng.choice(len(ys), size=min(n, len(ys)), replace=False)
    yx = np.stack([ys[k], xs[k]], 1)
    return yx, points[ys[k], xs[k]].astype(np.float32)


def timed_infer(model: MoGe3, frames: np.ndarray) -> tuple[list[dict], float]:
    t0 = time.time()
    outs = [model.infer(f) for f in frames]
    return outs, time.time() - t0
