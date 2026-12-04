"""RAFT optical flow (torchvision raft_large) for background static points and tool motion."""
from __future__ import annotations
import numpy as np


class RAFT:
    def __init__(self, cfg: dict):
        import torch
        from torchvision.models.optical_flow import raft_large, Raft_Large_Weights
        self.torch = torch
        self.device = torch.device(cfg["perception"]["device"])
        w = Raft_Large_Weights.DEFAULT
        self.model = raft_large(weights=w).to(self.device).eval()
        self.tf = w.transforms()
        self.scale = float(cfg["perception"]["raft"]["scale"])

    def flow(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Flow from frame a to b (RGB uint8, same size). Returns [H',W',2] in pixels of the scaled frame."""
        import torch.nn.functional as F
        T = self.torch
        x = T.tensor(np.stack([a, b])).permute(0, 3, 1, 2).float().to(self.device)
        if self.scale != 1.0:
            h, w = x.shape[-2:]
            nh, nw = int(h * self.scale) // 8 * 8, int(w * self.scale) // 8 * 8
            x = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False)
        i1, i2 = self.tf(x[:1] / 255.0, x[1:] / 255.0)
        with T.inference_mode():
            f = self.model(i1, i2)[-1][0]
        return f.permute(1, 2, 0).cpu().numpy()
