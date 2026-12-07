"""Fixed-length video features (plan §4.4 E, F table).

f_MATTER (41-d) = 18 + 6 + 5 + 4 + 6 + 2
  18  log(1 + #trusted events) per pattern (V1–V6) × material (rigid, liquid, deformable)
   6  max Z per pattern;  0 = checked, no event;  −1 = pattern never checkable in this video
   5  strongest event: Z, t/T (−1 if none), material one-hot (zeros if none)
   4  interaction context: fraction of time with none / pour / wipe / cut ("none" = 1 if no context)
   6  quality: tracking success, occlusion ratio, #Q1 noise segments, Unknown ratio,
      background-registration failure ratio, mean check-window confidence C̄_win (0 if no window)
   2  coverage: fraction of objects with >= 1 trusted window, fraction of trusted windows (0, 0 if none)

M0+Qual (8-d) = quality 6 + coverage 2 (identical values to the M4 / Raw-q⁺ blocks, never from events).

Raw-q (21-d), per material (rigid, liquid, deformable) × 7:
  W_s max decrease, W_s max increase, max cumulative decrease, max cumulative increase,
  #E 1→0, #E 0→1, max |ΔN| of that material's names
Raw-q⁺ (48-d) = Raw-q 21 + context 4 + quality 6 + coverage 2 + time alignment 15
  alignment: per context (pour, wipe, cut) × {target Δq 1 s before, during, 1 s after, source Δq during,
  onset lag (time of largest target step within [t_s−1, t_e+1] minus t_s)}; context absent -> 0, 0, 0, 0, −1
All decreases / increases are reported as non-negative magnitudes; normalisation follows the material
proxy (relative for size / area, absolute for level).
"""
from __future__ import annotations
import numpy as np
from .engine.core import PATTERNS, norm_delta, windows, trusted

MATS = ("rigid", "liquid", "deformable")
MAT_GROUP = {"liquid_surface": "liquid"}


def _grp(m):
    return MAT_GROUP.get(m, m)


def _per_obj(check_conf):
    if len(check_conf) and isinstance(check_conf[0], (list, tuple, np.ndarray)):
        return [list(c) for c in check_conf]
    return [list(check_conf)] if len(check_conf) else []


def quality_block(objs, check_conf, extract_stats: dict) -> np.ndarray:
    flat = [c for o in _per_obj(check_conf) for c in o]
    return np.array([
        extract_stats.get("track_success", 0.0) if objs else 0.0,
        extract_stats.get("occlusion_ratio", 0.0),
        extract_stats.get("q1_segments", 0.0),
        extract_stats.get("unknown_ratio", 1.0) if objs else 1.0,
        extract_stats.get("bg_fail_ratio", 1.0),
        float(np.mean(flat)) if flat else 0.0,
    ], np.float32)


def coverage_block(objs, check_conf, tau_c: float) -> np.ndarray:
    per = [o for o in _per_obj(check_conf) if len(o)]
    if not per:
        return np.zeros(2, np.float32)
    flat = [c for o in per for c in o]
    n_obj = max(len(objs), len(per))
    return np.array([sum(1 for o in per if any(c >= tau_c for c in o)) / n_obj,
                     float(np.mean(np.asarray(flat) >= tau_c))], np.float32)


def context_block(objs, duration: float) -> np.ndarray:
    tot = {"pour": [], "wipe": [], "cut": []}
    for o in objs:
        for r in o.rels:
            # the 41-feature layout (plan §4.4) keeps the three interaction types; insert / melt / pour_ctx
            # (added in v3.15–v3.16) are not counted here, so the context block keeps its meaning
            if r.kind in tot:
                tot[r.kind].append((r.t_s, r.t_e))
    frac = {}
    for k, iv in tot.items():
        iv = sorted(iv)
        cov, cur = 0.0, None
        for a, b in iv:
            if cur is None or a > cur[1]:
                if cur:
                    cov += cur[1] - cur[0]
                cur = [a, b]
            else:
                cur[1] = max(cur[1], b)
        if cur:
            cov += cur[1] - cur[0]
        frac[k] = min(cov / max(duration, 1e-6), 1.0)
    return np.array([max(0.0, 1.0 - min(1.0, sum(frac.values()))), frac["pour"], frac["wipe"], frac["cut"]],
                    np.float32)


def matter_features(objs, events, check_conf, checkable_patterns: set, duration: float,
                    extract_stats: dict, tau_c: float) -> np.ndarray:
    ev = trusted(events, tau_c)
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


def qual_features(objs, check_conf, extract_stats, tau_c) -> np.ndarray:
    """M0+Qual: quality 6 + coverage 2."""
    return np.concatenate([quality_block(objs, check_conf, extract_stats), coverage_block(objs, check_conf, tau_c)])


def _proxy(o):
    return o.proxy if o.proxy in ("size", "level", "area3d") else "area"


def _cum(o, proxy):
    """Max cumulative decrease / increase over any pair t1 < t2 (normalised like the proxy)."""
    src = o.area if proxy == "area" else o.q
    idx = np.where(np.isfinite(src) & (o.present if proxy == "area" else True))[0]
    if len(idx) < 2:
        return 0.0, 0.0
    y = src[idx]
    dec = inc = 0.0
    run_max, run_min = y[0], y[0]
    for v in y[1:]:
        if proxy == "level":
            dec, inc = max(dec, run_max - v), max(inc, v - run_min)
        else:
            dec = max(dec, (run_max - v) / max(run_max, 1e-9))
            inc = max(inc, (v - run_min) / max(v, 1e-9))
        run_max, run_min = max(run_max, v), min(run_min, v)
    return float(dec), float(inc)


def raw_q_features(objs, cfg: dict, counts: dict | None = None) -> np.ndarray:
    Ws = cfg["engine"]["windows"]["short"]
    out = []
    for m in MATS:
        dec = inc = cdec = cinc = 0.0
        vanish = appear = 0
        names = set()
        for o in objs:
            if _grp(o.material) != m:
                continue
            names.add(o.obj.split("#")[0])
            proxy = _proxy(o)
            for a in windows(o, Ws, Ws / 2):
                d = norm_delta(o, a, a + Ws, Ws, None, proxy)
                if np.isfinite(d):
                    dec, inc = max(dec, -d), max(inc, d)
            cd, ci = _cum(o, proxy)
            cdec, cinc = max(cdec, cd), max(cinc, ci)
            vanish += sum(1 for d in o.disc if d.verified and d.kind == "vanish")
            appear += sum(1 for d in o.disc if d.verified and d.kind == "appear")
        dn = 0.0
        for n in names:
            if counts and n in counts:
                N = np.asarray(counts[n][0], float)
                dn = max(dn, float(np.max(np.abs(np.diff(N)))) if len(N) > 1 else 0.0)
        out += [dec, inc, cdec, cinc, float(vanish), float(appear), dn]
    f = np.asarray(out, np.float32)
    assert f.shape == (21,)
    return f


def alignment_block(objs) -> np.ndarray:
    out = []
    for kind in ("pour", "wipe", "cut"):
        pre, dur, post, srcd, lag = [], [], [], [], []
        for o in objs:
            proxy = _proxy(o)
            src = o.area if proxy == "area" else o.q
            for r in o.rels:
                if r.kind != kind:
                    continue
                if kind == "pour" and r.sign < 0:
                    d = norm_delta(o, r.t_s, r.t_e, max(r.t_e - r.t_s, 1e-3), None, proxy)
                    if np.isfinite(d):
                        srcd.append(d)
                    continue
                for lst, a, b in ((pre, r.t_s - 1, r.t_s), (dur, r.t_s, r.t_e), (post, r.t_e, r.t_e + 1)):
                    d = norm_delta(o, a, b, max(b - a, 1e-3), None, proxy)
                    if np.isfinite(d):
                        lst.append(d)
                m = np.where((o.t >= r.t_s - 1) & (o.t <= r.t_e + 1) & np.isfinite(src))[0]
                if len(m) >= 2:
                    lag.append(float(o.t[m[int(np.argmax(np.abs(np.diff(src[m])))) + 1]] - r.t_s))
        present = bool(pre or dur or post or srcd or lag)
        out += [float(np.mean(pre)) if pre else 0.0, float(np.mean(dur)) if dur else 0.0,
                float(np.mean(post)) if post else 0.0, float(np.mean(srcd)) if srcd else 0.0,
                float(np.median(lag)) if lag else (-1.0 if not present else 0.0)]
    return np.asarray(out, np.float32)


def raw_q_plus_features(objs, check_conf, duration, extract_stats, cfg, tau_c, counts=None) -> np.ndarray:
    f = np.concatenate([raw_q_features(objs, cfg, counts), context_block(objs, duration),
                        quality_block(objs, check_conf, extract_stats), coverage_block(objs, check_conf, tau_c),
                        alignment_block(objs)])
    assert f.shape == (48,), f.shape
    return f


# ---------------------------------------------------------------- 12/07 G2 liquid controls (pre-registration §4, §7.6)
TOOL_OBJS = {"hand", "sponge", "cloth", "rag", "towel", "knife", "faucet", "stream of liquid"}


def material_presence(objs) -> tuple[np.ndarray, np.ndarray]:
    """liq1: 1 if any SAM track has a liquid material (contained or on a surface), else 0 (main control M0+Liq).
    mat4: presence of rigid / contained liquid / surface liquid / any other material (supplementary M0+Mat4).
    Tools and the pour-stream prompt are not objects of the scene and are left out."""
    mats = {o.material for o in objs if o.obj.split("#")[0] not in TOOL_OBJS}
    liq = {"liquid", "liquid_surface"} & mats
    mat4 = np.array([float("rigid" in mats), float("liquid" in mats), float("liquid_surface" in mats),
                     float(bool(mats - {"rigid", "liquid", "liquid_surface"}))], np.float32)
    return np.array([float(bool(liq))], np.float32), mat4
