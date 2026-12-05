"""Rigid relative volume q = a_t^3 (plan §4.1).

1. Background static points (outside all object masks, consistent with flow) are aligned between
   the reference frame and frame t with a RANSAC similarity transform (Umeyama 1991). Because real
   camera motion is rigid, the background scale s_t != 1 is attributed to monocular depth-scale drift
   and divided out of frame t's point map.
2. Object keypoints are aligned the same way; q(t) = a_t^3 after the depth-scale correction.
3. If background alignment is unstable, U^Q = 0 (size checks Unknown, existence checks still apply).
"""
from __future__ import annotations
import numpy as np


def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = True):
    """Least-squares similarity dst ≈ s R src + t. Returns (s, R, t). src, dst: [N,3]."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    n = len(src)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / n
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var_s = (xs ** 2).sum() / n
    s = (D * np.diag(S)).sum() / var_s if with_scale and var_s > 0 else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t


def ransac_similarity(src, dst, iters=500, thresh=0.02, min_inliers=8, rng=None):
    """RANSAC over minimal 3-point samples; threshold is relative to the point-cloud scale.

    Returns dict(s, R, t, inlier_ratio, ok, residual).
    """
    rng = rng or np.random.default_rng(0)
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    n = len(src)
    if n < max(3, min_inliers):
        return dict(s=np.nan, R=np.eye(3), t=np.zeros(3), inlier_ratio=0.0, ok=False, residual=np.nan)
    scale = np.linalg.norm(dst - dst.mean(0), axis=1).mean() + 1e-9
    best = None
    for _ in range(iters):
        idx = rng.choice(n, 3, replace=False)
        try:
            s, R, t = umeyama(src[idx], dst[idx])
        except np.linalg.LinAlgError:
            continue
        if not np.isfinite(s) or s <= 0:
            continue
        err = np.linalg.norm((s * (R @ src.T)).T + t - dst, axis=1) / scale
        inl = err < thresh
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < min_inliers:
        return dict(s=np.nan, R=np.eye(3), t=np.zeros(3), inlier_ratio=0.0 if best is None else best.mean(),
                    ok=False, residual=np.nan)
    s, R, t = umeyama(src[best], dst[best])
    err = np.linalg.norm((s * (R @ src[best].T)).T + t - dst[best], axis=1) / scale
    return dict(s=s, R=R, t=t, inlier_ratio=float(best.mean()), ok=True, residual=float(np.median(err)))


def rigid_quantity(ref_bg, cur_bg, ref_obj, cur_obj, iters=500, thresh=0.02, min_inlier_ratio=0.5, rng=None,
                   s_bg_override=None):
    """q = a^3 for one frame pair, with background depth-scale correction.

    ref_bg/cur_bg: matched background 3D points [N,3]; ref_obj/cur_obj: matched object points [M,3].
    s_bg_override: background scale from another source (median depth ratio, fix F1); skips the background
    RANSAC. Returns dict(q, a, s_bg, bg_inlier, obj_inlier, valid, bg_source).
    """
    if s_bg_override is not None:
        if not (np.isfinite(s_bg_override) and s_bg_override > 0):
            return dict(q=np.nan, a=np.nan, s_bg=np.nan, bg_inlier=0.0, obj_inlier=0.0, valid=False,
                        bg_source="depth_ratio")
        bg = dict(ok=True, s=float(s_bg_override), inlier_ratio=1.0)
    else:
        bg = ransac_similarity(ref_bg, cur_bg, iters, thresh, rng=rng)
    src = "depth_ratio" if s_bg_override is not None else "ransac"
    if not bg["ok"] or bg["inlier_ratio"] < min_inlier_ratio:
        return dict(q=np.nan, a=np.nan, s_bg=bg["s"], bg_inlier=bg["inlier_ratio"], obj_inlier=0.0, valid=False,
                    bg_source=src)
    cur_obj_fixed = np.asarray(cur_obj, float) / bg["s"]          # undo depth-scale drift
    ob = ransac_similarity(ref_obj, cur_obj_fixed, iters, thresh, min_inliers=6, rng=rng)
    if not ob["ok"]:
        return dict(q=np.nan, a=np.nan, s_bg=bg["s"], bg_inlier=bg["inlier_ratio"], obj_inlier=ob["inlier_ratio"],
                    valid=False, bg_source=src)
    return dict(q=ob["s"] ** 3, a=ob["s"], s_bg=bg["s"], bg_inlier=bg["inlier_ratio"],
                obj_inlier=ob["inlier_ratio"], obj_residual=ob["residual"], valid=True, bg_source=src)
