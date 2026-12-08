"""Frame-level guards that turn a doubtful measurement into Unknown instead of a number (fixes F2–F4).

The rule follows GAUGE (missing masks stay missing, never filled in) and TAO-Amodal (occlusion is not
disappearance): if what we would measure is cut by the frame border, hidden behind another object, or the
container itself is only partly visible, the sample gets U^Q = 0 and the reason is counted.
"""
from __future__ import annotations
import numpy as np

LEVEL_REASONS = ("ok", "rel", "topdown", "empty", "no_container", "tilted", "few_columns", "occluded", "inserted",
                 "edge", "truncated", "liquid_missing", "other_view",
                 "shallow", "short_surface", "no_column", "steep_view",            # M2 (12/07)
                 "vol", "vol_fail", "bottom_cut")                                    # level_proxy=volume (12/08)


def touches_border(mask, px: int = 1) -> bool:
    """True if the mask has a pixel within `px` pixels of the image border."""
    if mask is None or px <= 0 or not mask.any():
        return False
    return bool(mask[:px].any() or mask[-px:].any() or mask[:, :px].any() or mask[:, -px:].any())


def border_sides(mask, px: int = 1) -> str:
    """Which frame borders the mask touches: subset of 'T' (top), 'B' (bottom), 'L', 'R'."""
    if mask is None or not mask.any():
        return ""
    return "".join(c for c, hit in (("T", mask[:px].any()), ("B", mask[-px:].any()), ("L", mask[:, :px].any()),
                                    ("R", mask[:, -px:].any())) if hit)


def box_fill(mask) -> np.ndarray:
    """Filled bounding rectangle of a mask (same shape)."""
    out = np.zeros_like(mask, dtype=bool)
    if mask is None or not mask.any():
        return out
    ys, xs = np.nonzero(mask)
    out[ys.min():ys.max() + 1, xs.min():xs.max() + 1] = True
    return out


def mask_height(mask) -> int:
    ys = np.nonzero(np.asarray(mask).any(1))[0]
    return int(ys.max() - ys.min() + 1) if len(ys) else 0


def mask_aspect(mask) -> float:
    """Height / width of the mask's bounding box. A hidden top lowers the height but not the width, while the
    camera moving closer or away scales both, so the ratio separates truncation from zoom."""
    m = np.asarray(mask)
    xs = np.nonzero(m.any(0))[0]
    if not len(xs):
        return float("nan")
    return mask_height(m) / float(xs.max() - xs.min() + 1)


def merge_duplicate_containers(cmasks: dict, iou_min: float = 0.6, min_frames: int = 3) -> dict:
    """cmasks: {track: {t: mask}}. Tracks of the same physical container (e.g. bowl#1 and container#4, or one
    jar tracked as glass#2 and jar#5) have a high mask IoU whenever both are visible. Returns {track: rep};
    rep = the track with the largest total area in its group."""
    ks = list(cmasks)
    area = {k: sum(int(m.sum()) for m in cmasks[k].values() if m is not None) for k in ks}
    parent = {k: k for k in ks}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for i, a in enumerate(ks):
        for b in ks[i + 1:]:
            ious = []
            for t, ma in cmasks[a].items():
                mb = cmasks[b].get(t)
                if ma is None or mb is None or ma.shape != mb.shape:
                    continue
                u = (ma | mb).sum()
                if u:
                    ious.append((ma & mb).sum() / u)
            if len(ious) >= min_frames and np.median(ious) >= iou_min:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[rb if area[rb] < area[ra] else ra] = ra if area[rb] < area[ra] else rb
    groups: dict = {}
    for k in ks:
        groups.setdefault(find(k), []).append(k)
    rep = {}
    for members in groups.values():
        r = max(members, key=lambda k: area[k])
        for k in members:
            rep[k] = r
    return rep


def union_masks(cmasks: dict, members) -> dict:
    """Per-frame union of several tracks' masks."""
    out: dict = {}
    for k in members:
        for t, m in cmasks[k].items():
            if m is None:
                continue
            out[t] = m.copy() if t not in out else (out[t] | m if out[t].shape == m.shape else out[t])
    return out


def assign_container(liq_masks: dict, cmasks: dict, contain_min: float = 0.5, min_frames: int = 2):
    """Container holding a liquid (LabPics-style containment instead of raw overlap).

    For each frame where both are visible: containment = |liquid ∩ filled box of container| / |liquid|.
    The box is used because a container mask may leave out part of its contents. The container with the
    largest median containment wins if it is >= contain_min; otherwise None (surface liquid).
    Returns (container track or None, median containment)."""
    best, best_c = None, 0.0
    for k, cm in cmasks.items():
        vals = []
        for t, lm in liq_masks.items():
            m = cm.get(t)
            if lm is None or m is None or lm.shape != m.shape or not lm.any():
                continue
            vals.append((lm & box_fill(m)).sum() / lm.sum())
        if len(vals) >= min_frames:
            c = float(np.median(vals))
            if c > best_c:
                best, best_c = k, c
    return (best, best_c) if best_c >= contain_min else (None, best_c)


def mask_iou(a, b) -> float:
    if a is None or b is None or a.shape != b.shape:
        return 0.0
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0


def fill_mask_gaps(masks: dict, frames, max_gap: int, iou_min: float = 0.7):
    """Container masks missing for a short time (SAM dropped the track) are filled from the nearest frames.

    For each frame in `frames` without a mask: take the nearest earlier and later native frames that have one,
    each at most `max_gap` frames away; if both exist and overlap (IoU >= iou_min, the container did not move),
    use the earlier mask. Longer gaps or a moved container stay missing (Unknown).
    Returns (masks with gaps filled, set of filled frames)."""
    have = sorted(t for t, m in masks.items() if m is not None and m.any())
    out, filled = dict(masks), set()
    if not have:
        return out, filled
    import bisect
    for t in frames:
        m = masks.get(t)
        if m is not None and m.any():
            continue
        j = bisect.bisect_left(have, t)
        prev = have[j - 1] if j > 0 else None
        nxt = have[j] if j < len(have) else None
        if prev is None or nxt is None or t - prev > max_gap or nxt - t > max_gap:
            continue
        if mask_iou(masks[prev], masks[nxt]) >= iou_min:
            out[t] = masks[prev]
            filled.add(t)
    return out, filled


def solidity(mask) -> float:
    """Mask area / convex hull area. A container cut by an occluder (ice pile, a hand, a kettle) has a notch, so
    its principal axis says nothing about tilt."""
    import cv2
    m = np.asarray(mask, np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return 0.0
    c = max(cs, key=cv2.contourArea)
    ha = cv2.contourArea(cv2.convexHull(c))
    return float(cv2.contourArea(c) / ha) if ha > 0 else 0.0


def rim_width(mask, top: int, height: int) -> float:
    """Median mask width over the rim band (top 10% of the container, at least 2 rows)."""
    band = np.asarray(mask)[top:top + max(2, int(0.1 * height))]
    w = [r.nonzero()[0] for r in band]
    w = [x.max() - x.min() + 1 for x in w if len(x)]
    return float(np.median(w)) if w else float("nan")


# ---------------------------------------------------------------- 12/07 M2 / M3 (switches in measure.*, default off)
SUPPORTS = {"plate", "tray", "saucer", "board", "cutting board", "table", "counter", "coaster", "mat", "stove",
            "shelf", "desk"}


def _z(pts, sel):
    """Median camera depth (MoGe point map, z forward) over a mask; NaN when nothing valid."""
    if pts is None or not np.any(sel):
        return np.nan
    z = np.asarray(pts, np.float32)[..., 2][sel]
    z = z[np.isfinite(z) & (z > 0)]
    return float(np.median(z)) if len(z) >= 5 else np.nan


def in_front(occ, container, pts, valid, margin: float = 0.02) -> bool:
    """M3: the occluder lies in front of the container where they overlap (depth smaller by > margin · depth).
    No usable depth -> True (keep the old, conservative 'occluded')."""
    v = np.ones_like(container, bool) if valid is None else np.asarray(valid, bool)
    zo = _z(pts, occ & container & v)
    zc = _z(pts, container & ~occ & v)
    if not (np.isfinite(zo) and np.isfinite(zc)):
        return True
    return zo < zc * (1.0 - margin)


def is_support(name: str, occ, c_top: int, c_bot: int) -> bool:
    """M3: a plate / tray / table under the container overlaps only its lowest part: not an occluder."""
    if name not in SUPPORTS:
        return False
    rows = np.nonzero(np.asarray(occ).any(1))[0]
    return bool(len(rows)) and rows.min() >= c_top + 0.6 * (c_bot - c_top + 1)


def surface_band_hit(occ, container, row_s: float, half: int, lim: float) -> bool:
    """M3: a hand blocks the level only when it covers the surface line (± half rows) inside the container."""
    band = np.zeros_like(container, bool)
    r0, r1 = max(0, int(row_s) - half), int(row_s) + half + 1
    band[r0:r1] = True
    return int((occ & container & band).sum()) > lim


def column_fill(liq, container, row_s: float, c_bot: int) -> float:
    """M2: share of the container area between the surface row and the bottom that the liquid mask covers.
    Low -> the 'surface' is a reflection / a top view, not a liquid column seen through the wall."""
    sel = np.zeros_like(container, bool)
    sel[int(row_s):c_bot + 1] = True
    sel &= container
    n = int(sel.sum())
    return float((liq & sel).sum()) / n if n else 0.0


def view_axis_angle(container, pts, valid, c_top: int, c_bot: int) -> float:
    """M2: angle (deg) between the camera ray to the container and its axis from the MoGe point map
    (median 3D point of the bottom rows -> of the rim rows, both on the near wall). ~90 = side view,
    small = looking down the axis. NaN when depth is unusable."""
    if pts is None:
        return float("nan")
    v = np.ones_like(container, bool) if valid is None else np.asarray(valid, bool)
    H = c_bot - c_top + 1
    band = max(2, H // 10)
    top = np.zeros_like(container, bool); top[c_top:c_top + band] = True
    bot = np.zeros_like(container, bool); bot[c_bot - band + 1:c_bot + 1] = True
    P = np.asarray(pts, np.float32)

    def med(sel):
        sel = sel & container & v
        x = P[sel]
        x = x[np.isfinite(x).all(1)]
        return np.median(x, 0) if len(x) >= 5 else None
    pt, pb = med(top), med(bot)
    if pt is None or pb is None:
        return float("nan")
    axis, ray = pt - pb, (pt + pb) / 2
    na, nr = np.linalg.norm(axis), np.linalg.norm(ray)
    if na < 1e-6 or nr < 1e-6:
        return float("nan")
    c = abs(float(axis @ ray) / (na * nr))
    return float(np.degrees(np.arccos(np.clip(c, 0, 1))))
