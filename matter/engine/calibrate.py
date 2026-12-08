"""Calibration on violation-free (CN) videos (plan §4.3).

Roles of data (v3.7):
  CN train videos -> change distributions: θ, slope, κ, δ_min, ε_M, null distributions for Z
  CN val videos   -> τ_video (FPR <= 10%) and τ_C (scripts/07_run_rules.py)
  test            -> reporting only
θ sample S_normal: |Δ̃_W q| over CN windows with U = 1 and no interaction within ±1 s (plan §4.3 formula).
Minimum data (rule fixed 12/06 before re-calibrating, docs/MEASURE_FIX_PLAN.md): θ needs >= min_scenes_theta source
scenes AND >= min_windows_theta windows (at α = 1% the quantile rests on the top windows); the others need
>= min_scenes_other scenes; below -> key missing (Unknown). Plan v3 had 100 / 50 scenes, which Physion-Eval CN-train
cannot reach for liquids (50 scenes in all).
pour_ctx windows (and nothing else nearby) give the pouring-video θ_pour, key (mat, proxy, W_s, "pour_ctx").
Incompatible keys are never merged (a³ vs h/H, sink vs source, duration bins). Every threshold gets a
source-scene bootstrap 95% CI (Thresholds.ci). If CN-train alone cannot reach the minimum, cross-fitting
over train+val CN is available in scripts/06_calibrate.py (--crossfit).
"""
from __future__ import annotations
from collections import defaultdict
import numpy as np
from .core import (Thresholds, windows, norm_delta, rel_delta, theil_sen, admissible, duration_bin, v6_spec, RELATIVE,
                   EXEMPT, _src, POUR_CTX)
from .series import ObjSeries


class _Acc:
    def __init__(self):
        self.v = defaultdict(list)
        self.s = defaultdict(list)

    def add(self, key, value, scene):
        if value is not None and np.isfinite(value):
            self.v[key].append(float(value))
            self.s[key].append(scene)

    def n_scenes(self, key):
        return len(set(self.s[key]))


def scene_bootstrap_ci(values, scenes, qq: float, n_boot: int = 1000, seed: int = 0):
    """95% CI of a quantile threshold by resampling source scenes."""
    rng = np.random.default_rng(seed)
    v, s = np.asarray(values), np.asarray(scenes)
    uniq = np.unique(s)
    if len(uniq) < 2:
        return (np.nan, np.nan)
    groups = {u: v[s == u] for u in uniq}
    est = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, len(uniq), replace=True)
        est.append(np.quantile(np.concatenate([groups[p] for p in pick]), qq))
    return float(np.quantile(est, 0.025)), float(np.quantile(est, 0.975))


def _near_rel(s: ObjSeries, a: float, b: float, margin: float = 1.0) -> bool:
    return bool(s.active_rels(a - margin, b + margin))


def calibrate(series: list[ObjSeries], scene_of: dict, cfg: dict, proxy_override: str | None = None,
              pooled_material: bool = False, alpha: float | None = None, n_boot: int = 0) -> Thresholds:
    from .core import configure
    configure(cfg)
    E = cfg["engine"]
    alpha = E["alpha"] if alpha is None else alpha
    Ws, Wg = E["windows"]["short"], E["windows"]["long"]
    th = Thresholds(pooled_material=pooled_material, alpha=alpha)
    self_on = str(E.get("liquid_tolerance", "dataset")) == "self"     # v2 (12/08, prereg §14)
    th.self_floor = float(E.get("self_floor", 0.02))
    th.self_min_windows = int(E.get("self_min_windows", 4))
    A_theta, A_slope, A_kappa, A_dmin, A_eps = _Acc(), _Acc(), _Acc(), _Acc(), _Acc()
    disc_k, disc_n = defaultdict(int), defaultdict(int)
    disc_sc = defaultdict(set)
    v6min = cfg["interaction"]["v6_min_cause_s"]
    # 12/07 pre-registration §6.1: compute Δ̃ for θ exactly as detection does, i.e. with the reference-stability
    # check (Theil–Sen slope of the reference window against the calibrated slope threshold). Without it a single
    # spiky reference sample let |Δ̃| exceed 1 and θ became unreachable in detection (rigid 1.5 s 1.03, surface 2.37).
    ref_stable = bool(E.get("calib_ref_stability", True))
    theta_jobs = []

    for s in series:
        if not pooled_material and s.material in EXEMPT:
            continue
        sc = scene_of[s.video_id]
        m = th.key_mat(s.material)
        proxy = proxy_override or s.proxy
        cont = proxy in ("size", "level", "area", "area3d")
        n_win = len(windows(s, Ws))
        for kind in ("vanish", "appear", "count_up", "count_down"):
            disc_n[(m, kind)] += n_win
            disc_sc[(m, kind)].add(sc)
        for d in s.disc:
            if d.verified and not d.explained:
                disc_k[(m, d.kind)] += 1
        if not cont:
            continue
        src = _src(s, proxy)
        theta_jobs.append((s, m, proxy, sc))                 # θ / ε_M windows: after the slope pass (below)
        for a in windows(s, Wg):
            if _near_rel(s, a, a + Wg) or s.in_unknown_context(a, a + Wg):
                continue
            mm = (s.t >= a) & (s.t <= a + Wg)
            if mm.sum() >= 3 and np.isfinite(src[mm]).sum() >= 3:
                med = np.nanmedian(src[mm])
                denom = med if proxy in RELATIVE and med > 1e-9 else 1.0
                A_slope.add((m, proxy), abs(theil_sen(s.t[mm], src[mm] / denom)), sc)
        for r in s.rels:
            D = r.t_e - r.t_s
            if D <= 0 or r.kind == POUR_CTX:                 # pour_ctx uses θ_pour, not κ
                continue
            d = rel_delta(s, r, cfg, proxy)
            if np.isfinite(d) and (r.sign == 0 or np.sign(d) == np.sign(r.sign)):
                A_kappa.add((m, proxy, r.kind), abs(d) / D, sc)
            if r.kind == "pour" and r.sign != 0 and D >= v6min and np.isfinite(d):
                A_dmin.add((m, proxy, duration_bin(D), "sink" if r.sign > 0 else "source"), r.sign * d, sc)

    def q(acc, key, qq, min_sc, name, min_win=0):
        n = acc.n_scenes(key)
        k_ = (name,) + (key if isinstance(key, tuple) else (key,))
        th.n_scenes[k_] = n
        th.n_windows[k_] = len(acc.v[key])
        if n < min_sc or len(acc.v[key]) < min_win:
            return None
        val = float(np.quantile(acc.v[key], qq))
        if n_boot:
            th.ci[(name,) + key] = scene_bootstrap_ci(acc.v[key], acc.s[key], qq, n_boot)
        return val

    for key in A_slope.v:
        th.slope[key] = q(A_slope, key, 1 - alpha, E["min_scenes_other"], "slope")
    for s, m, proxy, sc in theta_jobs:
        slope_thr = th.slope.get((m, proxy)) if ref_stable else None
        for W in (Ws, Wg):
            for a in windows(s, W):
                if s.in_unknown_context(a, a + W):
                    continue
                near = {r.kind for r in s.active_rels(a - 1.0, a + W + 1.0)}
                d = norm_delta(s, a, a + W, W, slope_thr, proxy)
                if not np.isfinite(d):
                    continue
                if not near:
                    A_theta.add((m, proxy, W), abs(d), sc)
                    if W == Wg:
                        A_eps.add((m, proxy), abs(d), sc)    # stationary-window measurement error
                elif near == {POUR_CTX} and W == Ws:         # pouring-video θ_pour (short windows only)
                    A_theta.add((m, proxy, W, POUR_CTX), abs(d), sc)

    for key in A_theta.v:
        th.theta[key] = q(A_theta, key, 1 - alpha, E["min_scenes_theta"], "theta", E.get("min_windows_theta", 0))

    if self_on:                                              # v2: k_W from |Δ|/σ(leave-one-window-out), liquids pooled
        from .core import SELF_MATS, SELF_PROXIES, QUIET_MARGIN, self_sigma
        A_self = _Acc()
        for s, m, proxy, sc in theta_jobs:
            if s.material not in SELF_MATS or proxy not in SELF_PROXIES:
                continue
            for W in (Ws, Wg):
                for a in windows(s, W):
                    if s.in_unknown_context(a, a + W) or s.active_rels(a - QUIET_MARGIN, a + W + QUIET_MARGIN):
                        continue
                    d = norm_delta(s, a, a + W, W, None, proxy)
                    sig = self_sigma(th, s, proxy, W, (a, a + W))
                    if np.isfinite(d) and sig is not None:
                        A_self.add((W,), abs(d) / sig, sc)
        for key in list(A_self.v):
            k = q(A_self, key, 1 - alpha, E["min_scenes_theta"], "self_k", E.get("min_windows_theta", 0))
            if k is not None:
                th.self_k[key[0]] = k
                th.self_null[key[0]] = np.sort(np.asarray(A_self.v[key], float))
    for key in A_kappa.v:
        th.kappa[key] = q(A_kappa, key, E["kappa_q"], E["min_scenes_other"], "kappa")
    for key in A_dmin.v:
        th.delta_min[key] = q(A_dmin, key, E["delta_min_q"], E["min_scenes_other"], "delta_min")
    for key in A_eps.v:
        th.eps_m[key] = q(A_eps, key, E["eps_m_q"], E["min_scenes_other"], "eps_m")
    for d in (th.theta, th.slope, th.kappa, th.delta_min, th.eps_m):
        for k in [k for k, v in d.items() if v is None]:
            del d[k]
    for key, n in disc_n.items():
        if len(disc_sc[key]) >= E["min_scenes_other"]:
            th.disc_rate[key] = (disc_k.get(key, 0), n)

    # null residual distributions with the calibrated 𝒜 (second pass, non-overlapping windows)
    nulls = defaultdict(list)
    for s in series:
        if not pooled_material and s.material in EXEMPT:
            continue
        m = th.key_mat(s.material)
        proxy = proxy_override or s.proxy
        if proxy not in ("size", "level", "area", "area3d"):
            continue
        for W, (lo, hi) in ((Ws, ("V1", "V2")), (Wg, ("V3", "V4"))):
            for a in windows(s, W):
                if s.in_unknown_context(a, a + W):
                    continue
                d = norm_delta(s, a, a + W, W, None, proxy)
                lu = admissible(th, s, a, W, True, proxy)
                if lu is None or not np.isfinite(d):
                    continue
                nulls[(m, proxy, lo, W)].append(max(lu[0] - d, 0.0))
                nulls[(m, proxy, hi, W)].append(max(d - lu[1], 0.0))
        for r in s.rels:
            spec = v6_spec(s, r, th, cfg, proxy)
            if spec is None:
                continue
            (l, u), b = spec
            d = r.sign * rel_delta(s, r, cfg, proxy)
            if np.isfinite(d):
                nulls[(m, proxy, "V6", b, "sink" if r.sign > 0 else "source")].append(max(l - d, 0.0))
    th.null = {k: np.sort(np.asarray(v)) for k, v in nulls.items()}
    return th


def count_table(series: list[ObjSeries], scene_of: dict, cfg: dict) -> list[dict]:
    """Source-scene counts per calibration combination (plan §5.6 step 1: '조합별 표본 수 집계')."""
    Ws, Wg = cfg["engine"]["windows"]["short"], cfg["engine"]["windows"]["long"]
    acc = defaultdict(set)
    for s in series:
        sc = scene_of[s.video_id]
        proxy = s.proxy
        if proxy in ("size", "level", "area3d"):
            if np.isfinite(s.q).sum() >= 2:
                acc[("theta", s.material, proxy)].add(sc)
        for r in s.rels:
            if r.kind == POUR_CTX:
                acc[("theta", s.material, proxy, POUR_CTX)].add(sc)
                continue
            acc[("kappa", s.material, proxy, r.kind)].add(sc)
            D = r.t_e - r.t_s
            if r.kind == "pour" and D >= cfg["interaction"]["v6_min_cause_s"]:
                acc[("delta_min", s.material, proxy, duration_bin(D), "sink" if r.sign > 0 else "source")].add(sc)
    E = cfg["engine"]
    # scene counts only (series with >= 2 measured samples). θ also needs min_windows_theta usable windows, which this
    # table does not count: whether a key passed is in thresholds_mat.csv (scenes, windows, value), not here.
    return [dict(key="|".join(map(str, k)), scenes=len(v),
                 min_scenes=E["min_scenes_theta"] if k[0] == "theta" else E["min_scenes_other"],
                 scenes_ok=len(v) >= (E["min_scenes_theta"] if k[0] == "theta" else E["min_scenes_other"]),
                 min_windows=E.get("min_windows_theta", 0) if k[0] == "theta" else 0)
            for k, v in sorted(acc.items(), key=str)]
