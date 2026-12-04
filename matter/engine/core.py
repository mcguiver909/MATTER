"""Interaction-conditioned admissible change, residuals, violation patterns V1–V6, Z and C (plan §4.2–4.3).

Symbols follow the plan:
  Δ̃_W q   normalised change over window W (rigid: relative to Q_ref; liquid: absolute h/H change)
  𝒜=[l,u] admissible interval from role sign σ, window W and cause duration D
  r        = max(l − Δ̃, 0, Δ̃ − u);  candidate events have r > 0
  Z        = −log10 p̂, p̂ = (k+1)/(n+1) over normal (CN-train) windows of the same key
  C        = min(c_trk, c_obs, c_meas, c_int)
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from .series import ObjSeries, Disc

PATTERNS = ("V1", "V2", "V3", "V4", "V5", "V6")


# ------------------------------------------------------------------ normalisation & windows
def theil_sen(t: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(y)
    t, y = t[m], y[m]
    if len(t) < 3:
        return np.nan
    i, j = np.triu_indices(len(t), 1)
    dt = t[j] - t[i]
    ok = dt > 0
    return float(np.median((y[j] - y[i])[ok] / dt[ok])) if ok.any() else np.nan


def q_ref(s: ObjSeries, a: float, W: float, slope_thr: float | None) -> float:
    """Stable reference amount before time a: median q in [a-W, a]; NaN if not stable (plan v3.8)."""
    m = (s.t >= a - W) & (s.t <= a) & s.Uq
    if m.sum() < 2:
        return np.nan
    if slope_thr is not None and np.isfinite(slope_thr):
        b = theil_sen(s.t[m], s.q[m])
        if np.isfinite(b) and abs(b) > slope_thr:
            return np.nan
    return float(np.median(s.q[m]))


def norm_delta(s: ObjSeries, a: float, b: float, W: float, slope_thr=None, proxy: str | None = None) -> float:
    """Δ̃ between the samples nearest to a and b; rigid relative, liquid absolute."""
    proxy = proxy or s.proxy
    src = s.area if proxy == "area" else s.q
    ia, ib = np.argmin(abs(s.t - a)), np.argmin(abs(s.t - b))
    qa, qb = src[ia], src[ib]
    if not (np.isfinite(qa) and np.isfinite(qb)) or (proxy != "area" and not (s.Uq[ia] and s.Uq[ib])):
        return np.nan
    d = qb - qa
    if proxy in ("size", "area"):
        ref = q_ref(s, a, W, slope_thr) if proxy == "size" else qa
        if not np.isfinite(ref) or ref <= 1e-6:
            return np.nan
        return d / ref
    return d   # level: absolute change of h/H


def windows(s: ObjSeries, W: float, step: float | None = None):
    """Window starts on a grid (non-overlapping when step=None -> step=W)."""
    step = step or W
    if len(s.t) == 0:
        return np.zeros(0)
    return np.arange(s.t[0], s.t[-1] - W + 1e-9, step)


# ------------------------------------------------------------------ thresholds container
@dataclass
class Thresholds:
    """Calibrated values; key = (material, proxy, W) or (material, proxy). Missing key -> Unknown."""
    theta: dict = field(default_factory=dict)        # (mat, proxy, W) -> θ
    slope: dict = field(default_factory=dict)        # (mat, proxy) -> |β| quantile
    kappa: dict = field(default_factory=dict)        # (mat, proxy, kind) -> rate per s
    delta_min: dict = field(default_factory=dict)    # (mat, proxy, D_bin) -> min cumulative change
    eps_m: dict = field(default_factory=dict)        # (mat, proxy) -> measurement error
    null: dict = field(default_factory=dict)         # (mat, proxy, pattern, W) -> sorted residual array
    disc_rate: dict = field(default_factory=dict)    # (mat, kind) -> (k, n) normal windows with verified transition
    n_scenes: dict = field(default_factory=dict)
    pooled_material: bool = False                    # R-agn / R-mat-obs: ignore material in keys

    def key_mat(self, m: str) -> str:
        return "*" if self.pooled_material else m


def admissible(th: Thresholds, s: ObjSeries, a: float, W: float, use_relations: bool, proxy: str):
    """𝒜 = [l, u] for window [a, a+W]; None if θ is unavailable (Unknown)."""
    m = th.key_mat(s.material)
    theta = th.theta.get((m, proxy, W))
    if theta is None:
        return None
    l, u = -theta, theta
    if use_relations:
        for r in s.active_rels(a, a + W):
            k = th.kappa.get((m, proxy, r.kind))
            if k is None:
                return None
            if r.sign > 0:
                u = max(u, k * W + theta)
            elif r.sign < 0 or r.kind == "cut":
                l = min(l, -(k * W + theta))
    return l, u


def residual(delta: float, lu) -> float:
    if lu is None or not np.isfinite(delta):
        return np.nan
    l, u = lu
    return max(l - delta, 0.0, delta - u)


def z_score(th: Thresholds, key, r: float) -> float:
    null = th.null.get(key)
    if null is None or len(null) == 0 or not np.isfinite(r):
        return np.nan
    k = len(null) - np.searchsorted(null, r, side="left")
    return float(-np.log10((k + 1) / (len(null) + 1)))


# ------------------------------------------------------------------ events
@dataclass
class Event:
    video_id: str
    obj: str
    material: str
    pattern: str
    t: float            # representative time (start of violation)
    t_confirm: float    # evidence complete
    r: float
    Z: float
    C: float
    source: str         # continuous | discrete
    tags: tuple = ()    # e.g. ("reverse",): change opposite to the role's expected direction


def _conf(s: ObjSeries, a: float, b: float, c_int: float = 1.0) -> float:
    m = (s.t >= a) & (s.t <= b)
    if m.sum() == 0:
        return 0.0
    half = (a + b) / 2
    c_trk = float(np.nanmedian(s.c_trk[m])) if np.isfinite(s.c_trk[m]).any() else 0.0
    left, right = m & (s.t <= half), m & (s.t >= half)
    c_obs = min(s.Uq[left].mean() if left.any() else 0.0, s.Uq[right].mean() if right.any() else 0.0) \
        if s.proxy in ("size", "level") else min(s.present[left].mean() if left.any() else 0.0, 1.0)
    c_meas = float(np.nanmedian(s.c_meas[m])) if np.isfinite(s.c_meas[m]).any() else 0.0
    return float(min(c_trk, c_obs, c_meas, c_int))


def _conf_disc(s: ObjSeries, dsc, Ws: float) -> float:
    """Discrete existence transition: the object is (by definition) not measurable after it vanishes, so
    confidence = min(tracking and measurement quality just before the transition, transition verification)."""
    m = (s.t >= dsc.t - Ws) & (s.t <= dsc.t) & s.present
    if m.sum() == 0:
        return 0.0
    c_trk = float(np.nanmedian(s.c_trk[m])) if np.isfinite(s.c_trk[m]).any() else 0.0
    c_meas = float(np.nanmedian(s.c_meas[m])) if np.isfinite(s.c_meas[m]).any() else 0.0
    return float(min(c_trk, c_meas, dsc.c_meas))


def rel_conf(s: ObjSeries, a: float, b: float) -> float:
    rs = s.active_rels(a, b)
    return min([r.c for r in rs]) if rs else 1.0


def detect(s: ObjSeries, th: Thresholds, cfg: dict, use_relations=True, use_v6=True, proxy=None,
           material_semantics=True) -> tuple[list[Event], list[float]]:
    """Run V1–V6 on one object. Returns (events, check-window confidences for coverage)."""
    proxy = proxy or s.proxy
    Ws, Wg = cfg["engine"]["windows"]["short"], cfg["engine"]["windows"]["long"]
    m = th.key_mat(s.material)
    slope_thr = th.slope.get((m, proxy))
    eps = th.eps_m.get((m, proxy))
    events, check_conf = [], []
    cont = proxy in ("size", "level", "area")
    step = max(np.median(np.diff(s.t)) if len(s.t) > 1 else Ws, 1e-3)

    # coverage: confidence of every non-overlapping short window (independent of violations)
    for a in windows(s, Ws):
        check_conf.append(_conf(s, a, a + Ws, rel_conf(s, a, a + Ws)) if cont else
                          float(np.nanmedian(s.c_trk[(s.t >= a) & (s.t <= a + Ws)])) if len(s.t) else 0.0)

    if cont:
        for W, pats in ((Ws, ("V1", "V2")), (Wg, ("V3", "V4"))):
            for a in windows(s, W, step):
                if s.in_unknown_context(a, a + W):
                    continue
                d = norm_delta(s, a, a + W, W, slope_thr, proxy)
                lu = admissible(th, s, a, W, use_relations, proxy)
                r = residual(d, lu)
                if not (np.isfinite(r) and r > 0):
                    continue
                if W == Ws:
                    pat = "V1" if d < lu[0] else "V2"
                else:
                    mm = (s.t >= a) & (s.t <= a + W)
                    src = s.area if proxy == "area" else s.q
                    b = theil_sen(s.t[mm], src[mm] / (np.nanmedian(src[mm]) if proxy in ("size", "area") else 1.0))
                    if not np.isfinite(b) or slope_thr is None or abs(b) <= slope_thr:
                        continue
                    pat = "V3" if b < 0 else "V4"
                C = _conf(s, a, a + W, rel_conf(s, a, a + W))
                Z = z_score(th, (m, proxy, pat, W), r)
                events.append(Event(s.video_id, s.obj, s.material, pat, a, a + W, r, Z, C, "continuous"))

    # discrete existence / count transitions (not passed through the residual)
    for dsc in s.disc:
        if not dsc.verified or dsc.explained:
            continue
        if material_semantics and s.material == "plume" and dsc.kind == "vanish":
            continue    # dispersing plume is normal
        if s.in_unknown_context(dsc.t - Ws, dsc.t + Ws):
            continue
        pat = {"vanish": "V1", "appear": "V2", "count_up": "V2", "count_down": "V1"}[dsc.kind]
        if use_relations and s.active_rels(dsc.t - Ws, dsc.t + Ws):
            r_ = s.active_rels(dsc.t - Ws, dsc.t + Ws)[0]
            if (r_.kind == "cut" and dsc.kind == "count_up") or (r_.kind == "pour" and dsc.kind == "appear" and s.material == "liquid"):
                continue
        k, n = th.disc_rate.get((m, dsc.kind), (None, None))
        Z = float(-np.log10((k + 1) / (n + 1))) if k is not None else np.nan
        C = _conf_disc(s, dsc, Ws)
        events.append(Event(s.video_id, s.obj, s.material, pat, dsc.t, dsc.t_confirm, np.inf, Z, C, "discrete"))

    # V5: return to the pre-decrease amount after a V1/V3 event
    v5 = []
    for e in events:
        if e.pattern not in ("V1", "V3"):
            continue
        if e.source == "discrete":
            back = [d for d in s.disc if d.kind == "appear" and d.verified and d.t > e.t and d.transient]
            if back:
                k, n = th.disc_rate.get((m, "appear"), (None, None))
                Z = float(-np.log10((k + 1) / (n + 1))) if k is not None else np.nan
                v5.append(Event(s.video_id, s.obj, s.material, "V5", back[0].t, back[0].t_confirm, np.inf, Z,
                                min(e.C, back[0].c_meas), "discrete"))
            continue
        if eps is None or not cont:
            continue
        src = s.area if proxy == "area" else s.q
        i_pre = np.argmin(abs(s.t - e.t))
        q_pre = src[i_pre]
        later = np.where((s.t > e.t_confirm) & np.isfinite(src))[0]
        for i in later:
            dd = (src[i] - q_pre) / (q_pre if proxy in ("size", "area") and q_pre > 1e-6 else 1.0)
            if abs(dd) <= eps:
                v5.append(Event(s.video_id, s.obj, s.material, "V5", s.t[i], s.t[i], abs(dd), e.Z, e.C, "continuous"))
                break
    events += v5

    # V6: expected state change mismatch (whole cause interval is one window, role-signed change)
    if use_v6 and use_relations and proxy == "level":
        for rel in s.rels:
            spec = v6_spec(s, rel, th, cfg, proxy)
            if spec is None:
                continue                      # Unknown for this relation
            (l, u), dbin = spec
            d = rel.sign * norm_delta(s, rel.t_s, rel.t_e, rel.t_e - rel.t_s, slope_thr, proxy)
            r = residual(d, (l, u))
            if np.isfinite(r) and r > 0 and d < l:
                theta = th.theta.get((m, proxy, Wg))
                tags = ("reverse",) if d < -theta else ()
                C = _conf(s, rel.t_s, rel.t_e, rel.c)
                Z = z_score(th, (m, proxy, "V6", dbin, _role(rel)), r)
                events.append(Event(s.video_id, s.obj, s.material, "V6", rel.t_s, rel.t_e, r, Z, C, "continuous", tags))
    # reverse tag on V1/V3 inside a pour interval for the sink (plan §4.3, counted with V6 as well)
    for i, e in enumerate(events):
        if e.pattern in ("V1", "V3") and any(r.kind == "pour" and r.sign > 0 for r in s.active_rels(e.t, e.t_confirm)):
            events[i] = Event(*[getattr(e, f) for f in ("video_id", "obj", "material", "pattern", "t", "t_confirm",
                                                        "r", "Z", "C", "source")], tags=tuple(set(e.tags) | {"reverse"}))
    return merge(events, cfg["engine"]["merge_gap_s"]), check_conf


def _role(rel) -> str:
    return "sink" if rel.sign > 0 else "source"


def v6_spec(s: ObjSeries, rel, th: "Thresholds", cfg: dict, proxy: str):
    """Admissible interval for the V6 window of one pour relation, or None (= Unknown).

    𝒜_V6 = [δ_min(D, role), κD + θ] on the role-signed change σΔ_D. Unknown when
      · the cause is shorter than v6_min_cause_s, or D falls outside calibrated duration bins
      · δ_min, κ, θ or ε_M is not calibrated for this key (too few normal scenes)
      · δ_min <= ε_M  (the lower bound is inside measurement noise: "did not rise" is not decidable)
      · l > u          (inconsistent bounds)
    """
    if rel.kind != "pour" or rel.sign == 0:
        return None
    D = rel.t_e - rel.t_s
    if D < cfg["interaction"]["v6_min_cause_s"]:
        return None
    m = th.key_mat(s.material)
    dbin = duration_bin(D)
    dmin = th.delta_min.get((m, proxy, dbin, _role(rel)))
    k = th.kappa.get((m, proxy, "pour"))
    theta = th.theta.get((m, proxy, cfg["engine"]["windows"]["long"]))
    eps = th.eps_m.get((m, proxy))
    if None in (dmin, k, theta, eps) or dmin <= eps:
        return None
    l, u = dmin, k * D + theta
    if l > u:
        return None
    return (l, u), dbin


def checkable(s: ObjSeries, th: "Thresholds", cfg: dict, use_relations=True, use_v6=True, proxy=None) -> set:
    """Patterns that could actually be checked for this object (feature value −1 when never checkable)."""
    proxy = proxy or s.proxy
    Ws, Wg = cfg["engine"]["windows"]["short"], cfg["engine"]["windows"]["long"]
    m = th.key_mat(s.material)
    out = set()
    if proxy in ("size", "level", "area"):
        for W, pats in ((Ws, ("V1", "V2")), (Wg, ("V3", "V4"))):
            if W == Wg and th.slope.get((m, proxy)) is None:
                continue
            for a in windows(s, W):
                if not s.in_unknown_context(a, a + W) and admissible(th, s, a, W, use_relations, proxy) is not None \
                        and np.isfinite(norm_delta(s, a, a + W, W, None, proxy)):
                    out |= set(pats)
                    break
        if th.eps_m.get((m, proxy)) is not None and out & {"V1", "V3"}:
            out.add("V5")
    if any(d.verified for d in s.disc):
        out |= {"V1", "V2", "V5"}
    if use_v6 and use_relations and proxy == "level":
        for rel in s.rels:
            if v6_spec(s, rel, th, cfg, proxy) is not None and \
                    np.isfinite(norm_delta(s, rel.t_s, rel.t_e, rel.t_e - rel.t_s, None, proxy)):
                out.add("V6")
                break
    return out


def duration_bin(D: float) -> str:
    return "2-3s" if D < 3 else ("3-5s" if D < 5 else "5s+")


def merge(events: list[Event], gap: float) -> list[Event]:
    """Merge same object & pattern events closer than `gap`; keep the strongest Z."""
    out = []
    for e in sorted(events, key=lambda x: (x.obj, x.pattern, x.t)):
        if out and out[-1].obj == e.obj and out[-1].pattern == e.pattern and e.t - out[-1].t_confirm <= gap:
            prev = out[-1]
            keep = e if (np.nan_to_num(e.Z, nan=-1) > np.nan_to_num(prev.Z, nan=-1)) else prev
            out[-1] = Event(prev.video_id, prev.obj, prev.material, prev.pattern, prev.t,
                            max(prev.t_confirm, e.t_confirm), keep.r, keep.Z, max(prev.C, e.C), keep.source,
                            tuple(sorted(set(prev.tags) | set(e.tags))))
        else:
            out.append(e)
    return out


def video_score(events: list[Event], check_conf: list[float], tau_c: float) -> tuple[float, dict]:
    """max Z over trusted events; 0 if trusted windows exist but no trusted event; NaN = Unknown."""
    trusted_windows = [c for c in check_conf if c >= tau_c]
    cov = dict(n_windows=len(check_conf), n_trusted=len(trusted_windows))
    if not trusted_windows:
        return np.nan, cov
    ev = [e for e in events if e.C >= tau_c and np.isfinite(e.Z)]
    return (max(e.Z for e in ev) if ev else 0.0), cov
