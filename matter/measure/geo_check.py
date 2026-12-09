"""Geometry check for existence candidates (v2geo, 12/09, after the val RAVE results; prereg §20).

The 2D checks (occlusion by a tracked mask, frame border, re-segmentation, minimum run / window) cannot see an
occluder that is not among the caption nouns, and they read 'the mask is gone' the same whether the surface behind
the object became visible or something covered it. The stored MoGe-3 point maps and RAFT flows (stage A, computed
around every track start / end) answer both. Only signs are used, never metric size: the depth at the object's last
(first) location is normalised by the median depth of a background ring around it in the same frame, so the
per-frame depth-scale drift that broke the size rule cancels.

Vanish at frame e (last present):
  R = object mask at the last geometry frame <= e (eroded), ring = background around R in that frame
  after = up to 3 geometry frames inside the check window where the object is absent; R and its ring are moved
  by the ring's median flow (camera motion), not by the object's flow
  rel = median over R of (z_after / ring_after) / (z_before / ring_before) - 1
    rel >  +reveal  -> the surface behind became visible: 'revealed' (full confidence)
    rel <  -occlude -> something is now in front of that location: held as 'occluded_depth'
    otherwise       -> 'flat' (the object sat on a surface at nearly its own depth; kept with reduced confidence)
  flow exit: the object's own median flow over the last geometry step, extrapolated over the check window, puts
  its centre outside the frame -> held as 'flow_exit'
Appear at frame s (first present): mirrored ('open' / 'occlusion_release' / 'flat' / 'flow_enter'), with the
'before' frames inside [s - window, s) and the object's flow extrapolated backwards.
No usable geometry (no frame in the window, too few valid points) -> 'no_geo', kept with reduced confidence.

c_meas is multiplied by the factor of its outcome (config measure.geo_factor), so a verified candidate with
geometric support ranks above one without it in Z ties and in tau_C. Every outcome is recorded in Transition.reason
as '<old reason>|geo:<outcome>' for the diagnostics.
"""
from __future__ import annotations
from dataclasses import replace
import numpy as np

DEFAULT_FACTOR = {"revealed": 1.0, "open": 1.0, "flat": 0.6, "no_geo": 0.75}
HOLD = {"occluded_depth", "occlusion_release", "flow_exit", "flow_enter"}
# caption words SAM was prompted with that name no object (seen on val: "each", "circle"); shapes / places / parts of a frame
NONOBJECT = {"each", "circle", "square", "triangle", "shape", "line", "side", "top", "bottom", "edge", "corner", "middle",
             "center", "centre", "left", "right", "front", "back", "background", "foreground", "surface", "area", "scene",
             "view", "image", "video", "frame", "shot", "camera", "part", "piece", "half", "end", "way", "time", "motion"}


def _erode(m: np.ndarray, r: int) -> np.ndarray:
    import cv2
    if r <= 0:
        return m
    k = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    e = cv2.erode(m.astype(np.uint8), k).astype(bool)
    return e if e.sum() >= 10 else m


def _dilate(m: np.ndarray, r: int) -> np.ndarray:
    import cv2
    k = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    return cv2.dilate(m.astype(np.uint8), k).astype(bool)


def _shift(m: np.ndarray, dy: float, dx: float) -> np.ndarray:
    iy, ix = int(round(dy)), int(round(dx))
    out = np.zeros_like(m)
    H, W = m.shape
    ys, xs = np.nonzero(m)
    ys, xs = ys + iy, xs + ix
    ok = (ys >= 0) & (ys < H) & (xs >= 0) & (xs < W)
    out[ys[ok], xs[ok]] = True
    return out


def _ring_flow(flows, i0: int, i1: int, ring: np.ndarray) -> tuple[float, float]:
    """Cumulative median flow of the ring pixels from geometry frame i0 to i1 (i1 > i0): camera motion."""
    dy = dx = 0.0
    for i in range(i0, i1):
        f = flows[i].astype(np.float32)
        r = _shift(ring, dy, dx) if (dy or dx) else ring
        if r.sum() < 10:
            break
        dx += float(np.median(f[..., 0][r]))
        dy += float(np.median(f[..., 1][r]))
    return dy, dx


def _norm_depth(points, valid, i: int, R: np.ndarray, ring: np.ndarray, min_px: int):
    z = points[i][..., 2].astype(np.float32)
    ok = valid[i] & np.isfinite(z) & (z > 0)
    r, g = R & ok, ring & ok
    if r.sum() < min_px or g.sum() < min_px:
        return None
    return z[r] / float(np.median(z[g]))


def check_transition(tr, kind: str, t: int, wend: int, mask_fn, S_idx, points, valid, flows, others_fn,
                     G, fps: float, cfg: dict) -> tuple[str, float]:
    """Outcome and rel for one candidate. mask_fn(t_native) -> geometry-grid mask or None (this object);
    others_fn(i) -> union of the other objects' masks at geometry frame i."""
    reveal = float(cfg.get("geo_reveal", 0.02))
    occl = float(cfg.get("geo_occlude", 0.02))
    min_px = int(cfg.get("geo_min_px", 20))
    erode = int(cfg.get("geo_erode_px", 1))
    ring_in, ring_out = int(cfg.get("geo_ring_in_px", 3)), int(cfg.get("geo_ring_out_px", 15))
    S = np.asarray(S_idx)
    H, W = G
    has = lambda i: (m := mask_fn(int(S[i]))) is not None and m.sum() >= min_px

    if kind == "vanish":
        ref = [i for i in range(len(S)) if S[i] <= t and S[i] >= t - fps and has(i)]
        cmp_ = [i for i in range(len(S)) if t < S[i] < wend and not has(i)][:3]
    else:
        ref = [i for i in range(len(S)) if S[i] >= t and S[i] <= t + fps and has(i)]
        cmp_ = [i for i in range(len(S)) if max(0, wend) <= S[i] < t and not has(i)][-3:]
    if not ref:
        return "no_geo", np.nan
    i_ref = ref[-1] if kind == "vanish" else ref[0]
    M = mask_fn(int(S[i_ref]))
    R = _erode(M, erode)

    # object motion: its own median flow over the adjacent geometry step, extrapolated over the window
    j = i_ref - 1 if kind == "vanish" else i_ref
    if 0 <= j < len(flows):
        src = mask_fn(int(S[j])) if kind == "vanish" else M
        if src is not None and src.sum() >= min_px:
            f = flows[j].astype(np.float32)
            v = np.array([np.median(f[..., 1][src]), np.median(f[..., 0][src])])     # (dy, dx) per step
            step_s = max((S[j + 1] - S[j]) / fps, 1e-3)
            span_s = (wend - t) / fps if kind == "vanish" else (t - wend) / fps
            ys, xs = np.nonzero(M)
            c = np.array([ys.mean(), xs.mean()]) + (1 if kind == "vanish" else -1) * v / step_s * span_s
            if not (0 <= c[0] < H and 0 <= c[1] < W):
                return ("flow_exit" if kind == "vanish" else "flow_enter"), np.nan

    if not cmp_:
        return "no_geo", np.nan
    ring_ref = _dilate(M, ring_out) & ~_dilate(M, ring_in) & ~others_fn(i_ref)
    d_ref = _norm_depth(points, valid, i_ref, R, ring_ref, min_px)
    if d_ref is None:
        return "no_geo", np.nan
    rels = []
    for i in cmp_:
        a, b = (i_ref, i) if i > i_ref else (i, i_ref)
        dy, dx = _ring_flow(flows, a, b, ring_ref if a == i_ref else _dilate(R, ring_out) & ~_dilate(R, ring_in))
        if i < i_ref:
            dy, dx = -dy, -dx
        Ri, ring_i = _shift(R, dy, dx), _shift(ring_ref, dy, dx) & ~others_fn(i)
        d_i = _norm_depth(points, valid, i, Ri, ring_i, min_px)
        if d_i is None:
            continue
        rels.append(float(np.median(d_i)) / float(np.median(d_ref)) - 1.0)
    if not rels:
        return "no_geo", np.nan
    rel = float(np.median(rels))
    if kind == "vanish":
        return ("revealed" if rel > reveal else "occluded_depth" if rel < -occl else "flat"), rel
    # appear: rel = before vs. the object; the location was farther before -> appeared in the open
    return ("open" if rel > reveal else "occlusion_release" if rel < -occl else "flat"), rel


def geo_check(trans, fps: float, T: int, window_s: float, mask_fn, S_idx, points, valid, flows, others_fn, G,
              cfg: dict):
    """Apply the geometry check to verified candidates; unverified ones pass through unchanged.
    Returns (transitions, records) with records = [(kind, t, outcome, rel)]."""
    fac = {**DEFAULT_FACTOR, **(cfg.get("geo_factor") or {})}
    win = int(round(window_s * fps))
    out, rec = [], []
    for d in trans:
        if not d.verified:
            out.append(d)
            continue
        if d.kind == "vanish":
            wend = d.gap_end if (d.transient and d.gap_end) else min(T, d.t_index + 1 + win)
        else:
            wend = max(0, d.t_index - win)
        oc, rel = check_transition(None, d.kind, int(d.t_index), int(wend), mask_fn, S_idx, points, valid, flows,
                                   others_fn, G, fps, cfg)
        rec.append((d.kind, int(d.t_index), oc, rel))
        if oc in HOLD:
            out.append(replace(d, verified=False, reason=f"{d.reason}|geo:{oc}"))
        else:
            out.append(replace(d, c_meas=float(d.c_meas) * float(fac.get(oc, 1.0)), reason=f"{d.reason}|geo:{oc}"))
    return out, rec
