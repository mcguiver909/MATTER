"""Fixed-length video features (plan §4.4).

f_MATTER (41-d) = 18 + 6 + 5 + 4 + 6 + 2
  18  log(1 + #events) per pattern (V1–V6) × material (rigid, liquid, deformable)
   6  max Z per pattern;  0 = checked, no event;  −1 = pattern never checkable in this video
   5  strongest event: Z, t/T (−1 if none), material one-hot (rigid, liquid, deformable; zeros if none)
   4  interaction context: fraction of time with none / pour / wipe / cut
   6  quality: tracking success, occlusion ratio, #flicker (Q1) segments, Unknown ratio,
      background-registration failure ratio, mean check-window confidence C̄_win
   2  coverage: checkable-object fraction, checkable-time fraction (0, 0 if nothing evaluable)

Raw-q (21-d): raw quantity summaries without 𝒜 or residuals
  per material (rigid, liquid, deformable) × 5: min Δ̃, max Δ̃, mean |Δ̃|, largest short-window drop, largest rise
  + verified vanish / appear counts per material (6)
Raw-q⁺ (48-d) = Raw-q 21 + context 4 + quality 6 + coverage 2 + action–change alignment 15
  alignment: per kind (pour-sink, wipe, cut) × (#relations, total duration, mean Δ̃ during, min Δ̃, max Δ̃)
The quality and coverage blocks are computed from check windows only (never from accepted events), so
M4, M0+Raw-q⁺ and M0+Qual receive identical values (v3.9).
"""
from __future__ import annotations
import numpy as np
from .engine.core import PATTERNS, norm_delta, windows

MATS = ("rigid", "liquid", "deformable")
MAT_GROUP = {"liquid_surface": "liquid"}


def _grp(m):
    return MAT_GROUP.get(m, m)


def quality_block(objs, check_conf, extract_stats: dict) -> np.ndarray:
    return np.array([
        extract_stats.get("track_success", 0.0),
        extract_stats.get("occlusion_ratio", 0.0),
        extract_stats.get("flicker_segments", 0.0),
        extract_stats.get("unknown_ratio", 1.0),
        extract_stats.get("bg_fail_ratio", 1.0),
        float(np.mean(check_conf)) if len(check_conf) else 0.0,
    ], np.float32)


def coverage_block(objs, check_conf, tau_c: float) -> np.ndarray:
    if not objs or not check_conf:
        return np.zeros(2, np.float32)
    per_obj = [o for o in objs if len(o.t)]
    return np.array([np.mean([1.0 if np.any(np.isfinite(o.q)) or o.present.any() else 0.0 for o in per_obj]),
                     float(np.mean(np.asarray(check_conf) >= tau_c))], np.float32)


def context_block(objs, duration: float) -> np.ndarray:
    tot = {"pour": 0.0, "wipe": 0.0, "cut": 0.0}
    for o in objs:
        for r in o.rels:
            tot[r.kind] = max(tot[r.kind], r.t_e - r.t_s)
    frac = {k: min(v / max(duration, 1e-6), 1.0) for k, v in tot.items()}
    return np.array([max(0.0, 1.0 - sum(frac.values())), frac["pour"], frac["wipe"], frac["cut"]], np.float32)


def matter_features(objs, events, check_conf, checkable_patterns: set, duration: float,
                    extract_stats: dict, tau_c: float) -> np.ndarray:
    ev = [e for e in events if e.C >= tau_c and np.isfinite(e.Z)]
    cnt = np.zeros((6, 3), np.float32)
    for e in ev:
        if _grp(e.material) in MATS:
            cnt[PATTERNS.index(e.pattern), MATS.index(_grp(e.material))] += 1
    maxz = np.array([max([e.Z for e in ev if e.pattern == p], default=0.0) if p in checkable_patterns else -1.0
                     for p in PATTERNS], np.float32)
    if ev:
        top = max(ev, key=lambda e: e.Z)
        oh = [1.0 if _grp(top.material) == m else 0.0 for m in MATS]
        strongest = np.array([top.Z, top.t / max(duration, 1e-6)] + oh, np.float32)
    else:
        strongest = np.array([0.0, -1.0, 0.0, 0.0, 0.0], np.float32)
    f = np.concatenate([np.log1p(cnt).ravel(), maxz, strongest, context_block(objs, duration),
                        quality_block(objs, check_conf, extract_stats), coverage_block(objs, check_conf, tau_c)])
    assert f.shape == (41,), f.shape
    return f


def raw_q_features(objs, cfg: dict) -> np.ndarray:
    Ws = cfg["engine"]["windows"]["short"]
    out = []
    for m in MATS:
        ds, short = [], []
        for o in objs:
            if _grp(o.material) != m:
                continue
            proxy = o.proxy if o.proxy in ("size", "level") else "area"
            for a in windows(o, Ws):
                d = norm_delta(o, a, a + Ws, Ws, None, proxy)
                if np.isfinite(d):
                    short.append(d)
            if len(o.t) > 1:
                d = norm_delta(o, o.t[0], o.t[-1], o.t[-1] - o.t[0], None, proxy)
                if np.isfinite(d):
                    ds.append(d)
        allv = ds + short
        out += [min(allv, default=0.0), max(allv, default=0.0), float(np.mean(np.abs(allv))) if allv else 0.0,
                -min(short, default=0.0), max(short, default=0.0)]
    for m in MATS:
        out += [float(sum(1 for o in objs if _grp(o.material) == m for d in o.disc if d.verified and d.kind == "vanish")),
                float(sum(1 for o in objs if _grp(o.material) == m for d in o.disc if d.verified and d.kind == "appear"))]
    f = np.asarray(out, np.float32)
    assert f.shape == (21,)
    return f


def alignment_block(objs) -> np.ndarray:
    out = []
    for kind, sign in (("pour", +1), ("wipe", -1), ("cut", 0)):
        n, dur, dd = 0, 0.0, []
        for o in objs:
            proxy = o.proxy if o.proxy in ("size", "level") else "area"
            for r in o.rels:
                if r.kind != kind or (kind == "pour" and r.sign != sign):
                    continue
                n += 1
                D = r.t_e - r.t_s
                dur += D
                d = norm_delta(o, r.t_s, r.t_e, max(D, 1e-3), None, proxy)
                if np.isfinite(d):
                    dd.append(d)
        out += [float(n), dur, float(np.mean(dd)) if dd else 0.0, min(dd, default=0.0), max(dd, default=0.0)]
    return np.asarray(out, np.float32)


def raw_q_plus_features(objs, check_conf, duration, extract_stats, cfg, tau_c) -> np.ndarray:
    f = np.concatenate([raw_q_features(objs, cfg), context_block(objs, duration),
                        quality_block(objs, check_conf, extract_stats), coverage_block(objs, check_conf, tau_c),
                        alignment_block(objs)])
    assert f.shape == (48,), f.shape
    return f
