"""Separating perception error from physical violation (plan §5.5, extended).

Two tools, both reported next to the final AUROC:

1. Known-answer stress tests. We perturb normal (CN) dev videos so that the correct output is known by
   construction, then run the unchanged pipeline:
     zoom      progressive centre zoom (camera dolly)  -> rigid q ≈ 1, no trusted V1/V2      (depth scale)
     jitter    per-frame random scale on MoGe points   -> rigid q ≈ 1                         (registration)
     occlude   opaque untracked patch over an object   -> no trusted V1/V5 in that interval   (occlusion)
     erase     object inpainted away from t0           -> trusted V1 at t0 ± tolerance        (recall)
   The first three measure how often perception artefacts become "violations"; the last measures whether
   real disappearances are still caught.

2. Event-level evidence and attribution. Every predicted event keeps its confidence components; a first-guess
   cause is assigned from the weakest component, and a human confirms it (AI draft -> human review, v3.13).
"""
from __future__ import annotations
import numpy as np

from .engine.series import ObjSeries
from .engine.core import Event, trusted as _trusted_events

CAUSES = ("tracking", "depth_scale", "level_measurement", "interaction", "candidate_violation")


# ------------------------------------------------------------------ event evidence
def event_evidence(e: Event, s: ObjSeries, stats: dict) -> dict:
    m = (s.t >= e.t) & (s.t <= max(e.t_confirm, e.t + 1e-6))
    pre = (s.t >= e.t - 0.5) & (s.t <= e.t)
    win = m | pre
    rels = s.active_rels(e.t, e.t_confirm)
    disc = [d for d in s.disc if abs(d.t - e.t) < 0.5]
    return dict(
        video_id=e.video_id, obj=e.obj, material=e.material, pattern=e.pattern, t=e.t, t_confirm=e.t_confirm,
        Z=e.Z, C=e.C, source=e.source, tags=",".join(e.tags),
        c_trk=float(np.nanmedian(s.c_trk[win])) if win.any() else np.nan,
        c_obs=float(s.Uq[win].mean()) if win.any() else np.nan,
        c_meas=float(np.nanmedian(s.c_meas[win])) if win.any() else np.nan,
        c_int=min([r.c for r in rels]) if rels else 1.0,
        rel_kinds=",".join(sorted({r.kind for r in rels})),
        transient=any(d.transient for d in disc), disc_verified=any(d.verified for d in disc),
        bg_fail_ratio=stats.get("bg_fail_ratio", np.nan), occlusion_ratio=stats.get("occlusion_ratio", np.nan),
        flicker=stats.get("flicker_segments", np.nan),
    )


def auto_attribution(ev: dict, weak: float = 0.6) -> str:
    """First-guess cause from the weakest evidence component (a human confirms or corrects it)."""
    comps = {"tracking": ev["c_trk"], "measurement": ev["c_meas"], "interaction": ev["c_int"]}
    comps = {k: (v if np.isfinite(v) else 0.0) for k, v in comps.items()}
    k = min(comps, key=comps.get)
    if comps[k] >= weak and not (ev["material"] == "rigid" and ev.get("bg_fail_ratio", 0) > 0.5):
        return "candidate_violation"
    if k == "tracking" or (ev["source"] == "discrete" and ev.get("flicker", 0) > 2):
        return "tracking"
    if k == "interaction":
        return "interaction"
    return "depth_scale" if ev["material"] == "rigid" else "level_measurement"


# ------------------------------------------------------------------ perturbations (frames: T x H x W x 3 uint8)
def zoom(frames: np.ndarray, max_zoom: float = 1.3) -> np.ndarray:
    import cv2
    T, H, W = frames.shape[:3]
    out = np.empty_like(frames)
    for t in range(T):
        z = 1 + (max_zoom - 1) * t / max(T - 1, 1)
        h, w = int(H / z), int(W / z)
        y0, x0 = (H - h) // 2, (W - w) // 2
        out[t] = cv2.resize(frames[t, y0:y0 + h, x0:x0 + w], (W, H), interpolation=cv2.INTER_LINEAR)
    return out


def occlude(frames: np.ndarray, box_xyxy, t0: int, t1: int, color=(128, 128, 128)) -> np.ndarray:
    out = frames.copy()
    x0, y0, x1, y1 = [int(v) for v in box_xyxy]
    out[t0:t1, y0:y1, x0:x1] = color
    return out


def erase(frames: np.ndarray, masks: dict, t0: int, dilate: int = 7) -> np.ndarray:
    """Inpaint the object away from frame t0 on (masks: {t: HxW bool} at frame resolution)."""
    import cv2
    out = frames.copy()
    k = np.ones((dilate, dilate), np.uint8)
    last = None
    for t in range(t0, len(frames)):
        m = masks.get(t, last)
        if m is None:
            continue
        last = m
        mm = cv2.dilate(m.astype(np.uint8), k)
        out[t] = cv2.inpaint(frames[t], mm, 5, cv2.INPAINT_TELEA)
    return out


def jitter_points(points: list, sigma: float = 0.1, seed: int = 0) -> list:
    """Multiply each frame's point map by a random global scale (simulated monocular depth-scale drift)."""
    rng = np.random.default_rng(seed)
    return [p * np.float16(np.exp(rng.normal(scale=sigma))) for p in points]


def write_video(frames: np.ndarray, path: str, fps: float):
    import cv2
    H, W = frames.shape[1:3]
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for f in frames:
        vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    vw.release()


# ------------------------------------------------------------------ scoring of stress tests
def rigid_q_error(objs: list[ObjSeries]) -> float:
    """Median |log q| over valid rigid samples (0 = perfectly stable size)."""
    v = [np.abs(np.log(o.q[o.Uq & (o.q > 0)])) for o in objs if o.material == "rigid"]
    v = np.concatenate(v) if v else np.array([])
    return float(np.median(v)) if len(v) else np.nan


def trusted(events, tau_c, patterns=None, t0=None, t1=None):
    return [e for e in _trusted_events(events, tau_c) if (patterns is None or e.pattern in patterns)
            and (t0 is None or (e.t < t1 and e.t_confirm > t0))]
