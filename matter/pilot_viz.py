"""Drawing helpers shared by the pilot figures (63, 67, 68, 69b)."""
from __future__ import annotations
import numpy as np

# one fixed colour per same-noun track (RGB), the same in the frames and in the time series
TRACK_COLORS = [(230, 60, 50), (40, 110, 220), (30, 160, 90), (240, 150, 20), (140, 80, 200), (20, 170, 190), (220, 90, 160), (120, 120, 40)]


def overlay(frame, masks, colors, alpha=0.45):
    import cv2
    out = frame.copy()
    H, W = frame.shape[:2]
    for m, col in zip(masks, colors):
        if m is None:
            continue
        mm = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
        out[mm] = (alpha * np.array(col) + (1 - alpha) * out[mm]).astype(np.uint8)
        cs, _ = cv2.findContours(mm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cs, -1, tuple(int(c) for c in col), 2)
    return out


def flow_rgb(fl):
    import cv2
    mag, ang = cv2.cartToPolar(fl[..., 0].astype(np.float32), fl[..., 1].astype(np.float32))
    hsv = np.zeros((*fl.shape[:2], 3), np.uint8)
    hsv[..., 0] = (ang * 180 / np.pi / 2).astype(np.uint8); hsv[..., 1] = 255
    hsv[..., 2] = np.clip(mag / (np.percentile(mag, 99) + 1e-6) * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def strip(frames, tracks, ks, ts, fps, ref_mask=None):
    """RGB overlays of tracks ks at frames ts; ref_mask (last seen location) is outlined in yellow where track ks[0]
    is absent."""
    out = []
    for t in ts:
        ms = [tracks[k]["masks"].get(t) for k in ks]
        img = overlay(frames[t], ms, [TRACK_COLORS[i % len(TRACK_COLORS)] for i in range(len(ks))], alpha=0.35)
        if ref_mask is not None and ms[0] is None:
            img = overlay(img, [ref_mask], [(255, 200, 0)], alpha=0.1)
        out.append(img)
    return out
