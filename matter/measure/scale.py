"""Depth-scale drift of per-frame monocular point maps and the common-mode check (measurement fix F1).

Per-frame monocular depth flickers in scale over time (the problem Video Depth Anything and DepthCrafter
address with temporally consistent models). Instead of a new model we fix one scale factor per frame from the
background, in the spirit of the scale/shift alignment of SpatialTrackerV2 and the median-scaling convention
of monocular depth evaluation (s = median ratio of depths):

  bg_depth_ratio      s_t = median_i z_t(i) / z_ref(i) over background points; rejected when the log ratios
                      spread (the background itself moved, or correspondences are wrong)
  frame_scale_series  s_t for every sampled frame against the first one, smoothed in log space; on a still
                      camera the same pixels are compared, so a textureless background needs no flow
  common_mode_frames  frames where every measured rigid object changes size by the same factor: a camera /
                      depth error, not a conservation violation -> those size samples become Unknown (U^Q = 0)

No code or weights from those projects are used.
"""
from __future__ import annotations
import numpy as np


def bg_depth_ratio(z_ref, z_cur, mad_max: float = 0.05, min_pts: int = 30) -> dict:
    """Median depth ratio of matched background points. Returns dict(s, n, mad, ok)."""
    z_ref = np.asarray(z_ref, float).ravel()
    z_cur = np.asarray(z_cur, float).ravel()
    ok = np.isfinite(z_ref) & np.isfinite(z_cur) & (z_ref > 1e-6) & (z_cur > 1e-6)
    n = int(ok.sum())
    if n < min_pts:
        return dict(s=np.nan, n=n, mad=np.nan, ok=False)
    lr = np.log(z_cur[ok] / z_ref[ok])
    med = float(np.median(lr))
    mad = float(np.median(np.abs(lr - med)))
    return dict(s=float(np.exp(med)), n=n, mad=mad, ok=bool(mad <= mad_max))


def smooth_log(s: np.ndarray, win: int = 3) -> np.ndarray:
    """Running median of log s (NaN-aware, odd window); NaN stays NaN."""
    s = np.asarray(s, float)
    out = np.full_like(s, np.nan)
    if win <= 1:
        return s.copy()
    h = win // 2
    ls = np.log(np.where(s > 0, s, np.nan))
    for i in range(len(s)):
        if not np.isfinite(ls[i]):
            continue
        w = ls[max(0, i - h):i + h + 1]
        w = w[np.isfinite(w)]
        out[i] = np.exp(np.median(w))
    return out


def frame_scale_series(points, valid, union, bg_ref, propagate, flows, *, static_px: float = 0.5,
                       mad_max: float = 0.05, min_pts: int = 30, win: int = 3) -> dict:
    """Scale s_i of every sampled frame against frame 0 from background depth ratios.

    points/valid/union: per sampled frame (geometry grid); bg_ref: [N, 2] background pixels at frame 0;
    propagate(yx, flows_chain, shape) moves pixels through flows. Returns dict(s, ok, static, mad)."""
    n = len(points)
    s = np.full(n, np.nan)
    ok = np.zeros(n, bool)
    static = np.zeros(n, bool)
    mad = np.full(n, np.nan)
    if bg_ref is None or n == 0:
        return dict(s=s, ok=ok, static=static, mad=mad)
    G = union[0].shape
    z0 = points[0][bg_ref[:, 0], bg_ref[:, 1], 2].astype(float)
    s[0], ok[0], static[0], mad[0] = 1.0, True, True, 0.0
    for i in range(1, n):
        moved = propagate(bg_ref, flows[:i], G)
        disp = np.median(np.linalg.norm(moved - bg_ref, axis=1))
        static[i] = disp < static_px
        yx = bg_ref if static[i] else moved
        keep = ~union[i][yx[:, 0], yx[:, 1]] & valid[i][yx[:, 0], yx[:, 1]]
        r = bg_depth_ratio(z0[keep], points[i][yx[keep, 0], yx[keep, 1], 2], mad_max, min_pts)
        mad[i] = r["mad"]
        if r["ok"]:
            s[i], ok[i] = r["s"], True
    s_sm = smooth_log(np.where(ok, s, np.nan), win)
    return dict(s=s_sm, ok=ok & np.isfinite(s_sm), static=static, mad=mad)


def common_mode_frames(log_a: np.ndarray, dev: float = 0.10, spread: float = 0.05, min_objs: int = 2) -> np.ndarray:
    """log_a: [objects, frames] log linear size ratio (NaN = not measured). A frame is common-mode when at
    least `min_objs` objects are measured, their median |log a| exceeds `dev` and every object sits within
    `spread` of that median (all objects scaled together). Returns a bool [frames] mask."""
    log_a = np.atleast_2d(np.asarray(log_a, float))
    out = np.zeros(log_a.shape[1], bool)
    for t in range(log_a.shape[1]):
        v = log_a[:, t]
        v = v[np.isfinite(v)]
        if len(v) < min_objs:
            continue
        m = np.median(v)
        if abs(m) > dev and np.all(np.abs(v - m) < spread):
            out[t] = True
    return out
