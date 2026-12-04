"""Calibration on violation-free (CN) videos (plan §4.3).

Roles of data (v3.7):
  CN train videos -> change distributions: θ, slope, κ, δ_min, ε_M, null distributions for Z
  CN val videos   -> τ_video (FPR <= 10%) and τ_C (scripts/07_run_rules.py)
  test            -> reporting only
Minimum independent source scenes: 100 for θ, 50 for the others; below -> key missing (Unknown).
Incompatible keys are never merged (a³ vs h/H, roles, duration bins).
"""
from __future__ import annotations
from collections import defaultdict
import numpy as np
from .core import Thresholds, windows, norm_delta, theil_sen, admissible, residual, duration_bin, v6_spec
from .series import ObjSeries


class _Acc:
    def __init__(self):
        self.v = defaultdict(list)
        self.sc = defaultdict(set)

    def add(self, key, value, scene):
        if np.isfinite(value):
            self.v[key].append(float(value))
            self.sc[key].add(scene)


def calibrate(series: list[ObjSeries], scene_of: dict, cfg: dict, proxy_override: str | None = None,
              pooled_material: bool = False) -> Thresholds:
    E = cfg["engine"]
    Ws, Wg = E["windows"]["short"], E["windows"]["long"]
    th = Thresholds(pooled_material=pooled_material)
    A_theta, A_slope, A_kappa, A_dmin = _Acc(), _Acc(), _Acc(), _Acc()
    disc_k, disc_n = defaultdict(int), defaultdict(int)
    disc_sc = defaultdict(set)

    for s in series:
        sc = scene_of[s.video_id]
        m = th.key_mat(s.material)
        proxy = proxy_override or s.proxy
        cont = proxy in ("size", "level", "area")
        n_win = len(windows(s, Ws))
        for kind in ("vanish", "appear", "count_up", "count_down"):
            disc_n[(m, kind)] += n_win
            disc_sc[(m, kind)].add(sc)
        for d in s.disc:
            if d.verified and not d.explained:
                disc_k[(m, d.kind)] += 1
        if not cont:
            continue
        for W in (Ws, Wg):
            for a in windows(s, W):
                if s.active_rels(a, a + W) or s.in_unknown_context(a, a + W):
                    continue
                A_theta.add((m, proxy, W), abs(norm_delta(s, a, a + W, W, None, proxy)), sc)
        src = s.area if proxy == "area" else s.q
        for a in windows(s, Wg):
            if s.active_rels(a, a + Wg):
                continue
            mm = (s.t >= a) & (s.t <= a + Wg)
            if mm.sum() >= 3 and np.isfinite(src[mm]).sum() >= 3:
                denom = np.nanmedian(src[mm]) if proxy in ("size", "area") else 1.0
                if denom and np.isfinite(denom):
                    A_slope.add((m, proxy), abs(theil_sen(s.t[mm], src[mm] / denom)), sc)
        for r in s.rels:
            D = r.t_e - r.t_s
            if D <= 0:
                continue
            d = norm_delta(s, r.t_s, r.t_e, D, None, proxy)
            if np.isfinite(d) and (r.sign == 0 or np.sign(d) == np.sign(r.sign)):
                A_kappa.add((m, proxy, r.kind), abs(d) / D, sc)
            if r.kind == "pour" and r.sign != 0 and D >= cfg["interaction"]["v6_min_cause_s"] and np.isfinite(d):
                # role-signed cumulative change; sink and source are kept as separate keys (no merging)
                A_dmin.add((m, proxy, duration_bin(D), "sink" if r.sign > 0 else "source"), r.sign * d, sc)

    def q(acc, key, qq, min_sc):
        if len(acc.sc[key]) < min_sc:
            return None
        return float(np.quantile(acc.v[key], qq))

    for key in A_theta.v:
        th.theta[key] = q(A_theta, key, 1 - E["alpha"], E["min_scenes_theta"])
        th.n_scenes[("theta",) + key] = len(A_theta.sc[key])
    for key in A_slope.v:
        th.slope[key] = q(A_slope, key, 1 - E["alpha"], E["min_scenes_other"])
    for key in A_kappa.v:
        th.kappa[key] = q(A_kappa, key, E["kappa_q"], E["min_scenes_other"])
    for key in A_dmin.v:
        th.delta_min[key] = q(A_dmin, key, E["delta_min_q"], E["min_scenes_other"])
    for (m, proxy, W), v in list(th.theta.items()):
        if W == Wg and v is not None:
            th.eps_m[(m, proxy)] = q(A_theta, (m, proxy, W), E["eps_m_q"], E["min_scenes_other"])
    th.theta = {k: v for k, v in th.theta.items() if v is not None}
    for d in (th.slope, th.kappa, th.delta_min, th.eps_m):
        for k in [k for k, v in d.items() if v is None]:
            del d[k]
    for key, n in disc_n.items():
        if len(disc_sc[key]) >= E["min_scenes_other"]:
            th.disc_rate[key] = (disc_k.get(key, 0), n)

    # null residual distributions with the calibrated 𝒜 (second pass)
    nulls = defaultdict(list)
    for s in series:
        m = th.key_mat(s.material)
        proxy = proxy_override or s.proxy
        if proxy not in ("size", "level", "area"):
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
            d = r.sign * norm_delta(s, r.t_s, r.t_e, r.t_e - r.t_s, None, proxy)
            if np.isfinite(d):
                nulls[(m, proxy, "V6", b, "sink" if r.sign > 0 else "source")].append(max(l - d, 0.0))
    th.null = {k: np.sort(np.asarray(v)) for k, v in nulls.items()}
    return th


def scene_bootstrap_ci(values: list[float], scenes: list[str], qq: float, n_boot: int = 1000, seed: int = 0):
    """95% CI of a quantile threshold by resampling source scenes."""
    rng = np.random.default_rng(seed)
    v, s = np.asarray(values), np.asarray(scenes)
    uniq = np.unique(s)
    groups = {u: v[s == u] for u in uniq}
    est = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, len(uniq), replace=True)
        est.append(np.quantile(np.concatenate([groups[p] for p in pick]), qq))
    return float(np.quantile(est, 0.025)), float(np.quantile(est, 0.975))
