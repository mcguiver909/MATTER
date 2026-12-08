"""Interaction-conditioned admissible change, residuals, violation patterns V1–V6, Z and C (plan §4.2–4.3).

Symbols follow the plan:
  Δ̃_W q   normalised change over window W: relative for rigid size / surface area (Q_ref = stable amount
           before a decrease, after an increase), absolute for liquid level h/H
  𝒜=[l,u] admissible interval from role sign σ, window W and cause duration D
  r        = max(l − Δ̃, 0, Δ̃ − u);  candidate events have r > 0
  Z        = −log10 p̂, p̂ = (k+1)/(n+1) over normal (CN-train) windows of the same key
  C        = min(c_trk, c_obs, c_meas, c_int)
Material coverage (plan §4.3 table): rigid V1–V5 (V3/V4 only with background registration), container liquid
V1–V6, surface liquid V1–V2, deformable existence V1/V2/V5, unknown material existence V1/V2;
plume / granular / viscoelastic / thin film are exempt (not checked) when material semantics are on.
"""
from __future__ import annotations
from dataclasses import MISSING, dataclass, field, fields, replace
import numpy as np
from .series import ObjSeries

PATTERNS = ("V1", "V2", "V3", "V4", "V5", "V6")
RELATIVE = ("size", "area", "area3d")          # proxies normalised by Q_ref
# relations with unknown direction (sign 0): an object dropped into a liquid ('insert'), or a caption that says
# liquid is poured when no pour relation was found ('pour_ctx'). Both widen 𝒜 by their calibrated rate κ only.
BOTH_WAYS = ("insert",)
# pour_ctx (caption says pouring, no pour relation found): judged with the pouring-video θ (m, proxy, W_s, "pour_ctx")
# calibrated on CN windows inside pour_ctx; long windows are not checked there (gradual change admissible, 12/06).
# It replaced the κ(pour_ctx) path, which never had enough CN scenes (calibration review 12/06).
POUR_CTX = "pour_ctx"
COVER = {                                      # material -> patterns that may be checked (plan §4.3 table)
    "rigid": {"V1", "V2", "V3", "V4", "V5"},
    "liquid": {"V1", "V2", "V3", "V4", "V5", "V6"},
    "liquid_surface": {"V1", "V2"},
    "deformable": {"V1", "V2", "V5"},
    "unknown": {"V1", "V2"},
}
EXEMPT = {"plume", "granular", "viscoelastic", "thin_film"}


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


def _src(s: ObjSeries, proxy: str):
    return s.area if proxy == "area" else s.q


def same_channel(s: ObjSeries, i: int, j: int, proxy: str) -> bool:
    """M4: both samples measured on the same level channel (always true without per-sample channels)."""
    ch = getattr(s, "chan", None)
    if ch is None or proxy == "area":
        return True
    return ch[i] == ch[j]


def q_ref(s: ObjSeries, a: float, W: float, slope_thr: float | None, proxy: str | None = None,
          side: str = "before") -> float:
    """Stable reference amount: median over [a−W, a] (before) or [a, a+W] (after); NaN if not stable."""
    proxy = proxy or s.proxy
    src = _src(s, proxy)
    m = ((s.t >= a - W) & (s.t <= a)) if side == "before" else ((s.t >= a) & (s.t <= a + W))
    m &= np.isfinite(src) & (s.present if proxy == "area" else True)
    if m.sum() < 2:
        return np.nan
    if slope_thr is not None and np.isfinite(slope_thr):
        med = np.median(src[m])
        b = theil_sen(s.t[m], src[m] / (med if proxy in RELATIVE and med > 1e-9 else 1.0))
        if np.isfinite(b) and abs(b) > slope_thr:
            return np.nan
    return float(np.median(src[m]))


def _end_median(s: ObjSeries, src, t: float, h: float):
    """θ diagnostics §7.3 (12/07): median of the finite samples in [t−h, t+h] on one level channel (the one of the
    sample nearest t). Fewer than two such samples -> NaN (not enough valid observations: withheld)."""
    m = (s.t >= t - h - 1e-9) & (s.t <= t + h + 1e-9) & np.isfinite(src)
    ch = getattr(s, "chan", None)
    if ch is not None and m.any():
        i0 = int(np.argmin(abs(s.t - t)))
        m &= ch == ch[i0]
    return float(np.median(src[m])) if m.sum() >= 2 else np.nan


# Pre-registration 12/07 §2.3: for liquid level in containers, a missing value at a window end may be replaced by
# the nearest measured sample within ±0.25 s, in 1.5 s windows only (0.5 s windows stay strict). Set from the
# config by configure(); every caller of norm_delta (calibration, detection, features, diagnostics) gets the same.
_LEVEL_END = {"W": 1.5, "near_s": 0.25}


def configure(cfg: dict) -> None:
    E = cfg.get("engine", {})
    _LEVEL_END["W"] = float(E.get("windows", {}).get("long", 1.5))
    _LEVEL_END["near_s"] = float(E.get("level_end_nearest_s", 0.25))


def _end_index(s: ObjSeries, src, t: float, W: float, proxy: str) -> int:
    i = int(np.argmin(abs(s.t - t)))
    if np.isfinite(src[i]) or proxy != "level" or abs(W - _LEVEL_END["W"]) > 1e-6 or _LEVEL_END["near_s"] <= 0:
        return i
    ok = np.where(np.isfinite(src) & (abs(s.t - t) <= _LEVEL_END["near_s"] + 1e-9))[0]
    return int(ok[np.argmin(abs(s.t[ok] - t))]) if len(ok) else i


def norm_delta(s: ObjSeries, a: float, b: float, W: float, slope_thr=None, proxy: str | None = None,
               eps: float | None = None, end_med: float = 0.0) -> float:
    """Δ̃ between the samples nearest to a and b.
    Relative proxies: Δ / Q_ref with Q_ref = stable amount before a (decrease) or after b (increase);
    Unknown (NaN) when Q_ref is not stable or Q_ref <= ε_M. Level: absolute Δ(h/H)."""
    proxy = proxy or s.proxy
    src = _src(s, proxy)
    if len(s.t) == 0:
        return np.nan
    ia, ib = _end_index(s, src, a, W, proxy), _end_index(s, src, b, W, proxy)
    qa, qb = src[ia], src[ib]
    if not (np.isfinite(qa) and np.isfinite(qb)):
        return np.nan
    if not same_channel(s, ia, ib, proxy):
        return np.nan                                 # M4: rim-relative vs absolute level -> not comparable, Unknown
    if end_med and end_med > 0:                       # §7.3 option, off unless adopted: endpoint medians
        qa, qb = _end_median(s, src, s.t[ia], end_med), _end_median(s, src, s.t[ib], end_med)
        if not (np.isfinite(qa) and np.isfinite(qb)):
            return np.nan
    d = qb - qa
    if proxy in RELATIVE:
        if proxy == "area":
            ref = qa if d <= 0 else qb
        else:
            ref = q_ref(s, a, W, slope_thr, proxy, "before") if d <= 0 else q_ref(s, b, W, slope_thr, proxy, "after")
        floor = eps if (eps is not None and proxy == "size") else 1e-6
        if not np.isfinite(ref) or ref <= floor:
            return np.nan
        return d / ref
    return d


def rel_delta(s: ObjSeries, rel, cfg: dict, proxy: str | None = None) -> float:
    """Change of an object over a relation interval [t_s, t_e).

    Level proxy and a pour (fix F4): the container is often hidden by the pouring vessel or a hand *during*
    the pour, so the nearest single sample at t_s or t_e is frequently Unknown. Use the median of the measured
    levels in [t_s − w, t_s] and [t_e, t_e + w], widening up to `v6_search_s` when a side has no measured
    sample; still none -> NaN (Unknown). Other proxies / kinds: `norm_delta` as before."""
    proxy = proxy or s.proxy
    D = rel.t_e - rel.t_s
    if proxy != "level" or rel.kind != "pour":
        return norm_delta(s, rel.t_s, rel.t_e, D, None, proxy)
    I = cfg.get("interaction", {})
    w, wmax = float(I.get("v6_window_s", 0.5)), float(I.get("v6_search_s", 1.0))
    src = _src(s, proxy)
    ok = np.isfinite(src)

    ch = getattr(s, "chan", None)

    def side(lo_fn):
        r = w
        while True:
            a, b = lo_fn(r)
            sel = ok & (s.t >= a - 1e-9) & (s.t <= b + 1e-9)
            if sel.any():
                if ch is None:
                    return float(np.median(src[sel])), None
                # M4: one channel per side (the most frequent; ties -> absolute), median within it
                cs = [c for c in ch[sel]]
                c = max(sorted(set(cs)), key=lambda x: (cs.count(x), x == "abs"))
                sel = sel & (ch == c)
                return float(np.median(src[sel])), c
            if r >= wmax:
                return np.nan, None
            r = min(wmax, r + w)

    before, cb = side(lambda r: (rel.t_s - r, rel.t_s))
    after, ca = side(lambda r: (rel.t_e, rel.t_e + r))
    if ch is not None and cb != ca:
        return np.nan
    return after - before if np.isfinite(before) and np.isfinite(after) else np.nan


def windows(s: ObjSeries, W: float, step: float | None = None):
    step = step or W
    if len(s.t) == 0:
        return np.zeros(0)
    return np.arange(s.t[0], s.t[-1] - W + 1e-9, step)


# ------------------------------------------------------------------ thresholds container
@dataclass
class Thresholds:
    """Calibrated values. Missing key -> Unknown (never merged across incompatible keys)."""
    theta: dict = field(default_factory=dict)        # (mat, proxy, W) -> θ; (mat, proxy, W_s, "pour_ctx") -> θ_pour
    slope: dict = field(default_factory=dict)        # (mat, proxy) -> |β| quantile
    kappa: dict = field(default_factory=dict)        # (mat, proxy, kind) -> rate per s
    delta_min: dict = field(default_factory=dict)    # (mat, proxy, D_bin, role) -> min cumulative change
    eps_m: dict = field(default_factory=dict)        # (mat, proxy) -> measurement error
    null: dict = field(default_factory=dict)         # (mat, proxy, pattern, W[, role]) -> sorted residuals
    disc_rate: dict = field(default_factory=dict)    # (mat, kind) -> (k, n)
    n_scenes: dict = field(default_factory=dict)
    n_windows: dict = field(default_factory=dict)
    ci: dict = field(default_factory=dict)           # threshold -> (lo, hi) scene-bootstrap 95% CI
    pooled_material: bool = False
    alpha: float = 0.01
    # v2 (12/08, prereg §14): within-video tolerance for liquid quantities without a dataset θ
    self_k: dict = field(default_factory=dict)       # W -> k (99% quantile of |Δ|/σ on CN-train quiet windows)
    self_null: dict = field(default_factory=dict)    # W -> sorted |Δ|/σ of those windows (for Z)
    self_floor: float = 0.02
    self_min_windows: int = 4

    def __setstate__(self, state: dict):
        """θ tables pickled before a field was added (the v1 calib files lack self_k ...) get its default."""
        self.__dict__.update(state)
        for f in fields(self):
            if f.name not in self.__dict__:
                if f.default is not MISSING:
                    self.__dict__[f.name] = f.default
                elif f.default_factory is not MISSING:
                    self.__dict__[f.name] = f.default_factory()

    def key_mat(self, m: str) -> str:
        if self.pooled_material:
            return "*"
        return "liquid" if m == "liquid" else m


def in_pour_ctx(s: ObjSeries, a: float | None = None, b: float | None = None) -> bool:
    """A pour_ctx relation overlaps [a, b] (any time when a is None)."""
    if a is None:
        return any(r.kind == POUR_CTX for r in s.rels)
    return any(r.kind == POUR_CTX for r in s.active_rels(a, b))


SELF_MATS = ("liquid", "liquid_surface")
QUIET_MARGIN = 0.5      # v2: a quiet window has no relation within this many seconds (clips are only 5–8 s long)
SELF_PROXIES = ("level", "area3d")


def self_active(th: Thresholds, s: ObjSeries, proxy: str) -> bool:
    """v2: the within-video tolerance applies to this liquid quantity (switch on, no dataset θ for it)."""
    return bool(getattr(th, "self_k", None)) and s.material in SELF_MATS and proxy in SELF_PROXIES


def quiet_abs_deltas(s: ObjSeries, proxy: str, W: float, exclude=None) -> list:
    """|Δ| of the object's quiet windows: no relation within QUIET_MARGIN s, not in an unknown context, both ends measured,
    not overlapping `exclude` (the window under test)."""
    out = []
    for a in windows(s, W):
        b = a + W
        if exclude is not None and a < exclude[1] and b > exclude[0]:
            continue
        if s.in_unknown_context(a, b) or s.active_rels(a - QUIET_MARGIN, b + QUIET_MARGIN):
            continue
        d = norm_delta(s, a, b, W, None, proxy)
        if np.isfinite(d):
            out.append(abs(d))
    return out


def self_sigma(th: Thresholds, s: ObjSeries, proxy: str, W: float, exclude=None):
    """Robust spread of the object's own quiet changes (1.4826·median|Δ|, floored), or None if too few windows."""
    d = quiet_abs_deltas(s, proxy, W, exclude)
    if len(d) < getattr(th, "self_min_windows", 4):
        return None
    return max(1.4826 * float(np.median(d)), getattr(th, "self_floor", 0.02))


def self_z(th: Thresholds, W: float, ratio: float) -> float:
    null = getattr(th, "self_null", {}).get(W)
    if null is None or len(null) == 0 or not np.isfinite(ratio):
        return np.nan
    k = len(null) - np.searchsorted(null, ratio, side="left")
    return float(-np.log10((k + 1) / (len(null) + 1)))


def theta_of(th: Thresholds, s: ObjSeries, proxy: str, W: float, a: float | None = None, b: float | None = None,
             use_relations: bool = True):
    """θ for the window [a, b] of s. Inside pour_ctx (only when relations are used, i.e. R-full) the pouring-video
    θ_pour applies; it exists for W_s only, so long windows there get None (not checked). Elsewhere the basic θ.
    Every θ lookup of the engine goes through here (admissible, Q1 filter, V5)."""
    m = th.key_mat(s.material)
    if use_relations and in_pour_ctx(s, a, b):
        return th.theta.get((m, proxy, W, POUR_CTX))
    t = th.theta.get((m, proxy, W))
    if t is None and self_active(th, s, proxy):          # v2: k_W × the object's own quiet spread
        k = th.self_k.get(W)
        sig = self_sigma(th, s, proxy, W, (a, b) if a is not None and b is not None else None)
        if k is not None and sig is not None:
            return k * sig
    return t


def admissible(th: Thresholds, s: ObjSeries, a: float, W: float, use_relations: bool, proxy: str,
               t_change: float | None = None, tol: float = 0.1, role_free: bool = False):
    """𝒜 = [l, u] for window [a, a+W]; None if θ (or a needed κ) is unavailable (Unknown).
    A relation widens 𝒜 only if its evidence started no later than the change onset t_change (+tol): the cause
    must precede the effect (plan §4.2 step 1)."""
    m = th.key_mat(s.material)
    theta = theta_of(th, s, proxy, W, a, a + W, use_relations)     # θ_pour first inside pour_ctx (review 12/06)
    if theta is None:
        return None
    l, u = -theta, theta
    if use_relations:
        for r in s.active_rels(a, a + W):
            if r.kind == POUR_CTX:                       # already in θ_pour, no κ
                continue
            if t_change is not None and r.t_s > t_change + tol:
                continue
            k = th.kappa.get((m, proxy, r.kind))
            if k is None:
                return None
            if role_free:                                # ablation: context without source/sink roles
                u, l = max(u, k * W + theta), min(l, -(k * W + theta))
            elif r.sign > 0:
                u = max(u, k * W + theta)
            elif r.sign < 0 or r.kind == "cut":
                l = min(l, -(k * W + theta))
            elif r.kind in BOTH_WAYS:                    # direction unknown: gradual change either way
                u, l = max(u, k * W + theta), min(l, -(k * W + theta))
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


def z_is_capped(th: Thresholds, key, r: float) -> bool:
    """True when r exceeds every normal window (Z = log10(n+1), tied with all such events)."""
    null = th.null.get(key)
    return bool(null is not None and len(null) and np.isfinite(r) and r > null[-1])


# ------------------------------------------------------------------ events
@dataclass
class Event:
    video_id: str
    obj: str
    material: str
    pattern: str
    t: float            # representative time (plan §5.2 table)
    t_confirm: float    # evidence complete
    r: float
    Z: float
    C: float
    source: str         # continuous | discrete | q1
    tags: tuple = ()    # e.g. ("reverse",)
    parts: tuple = ()   # merged event: its original window events (each with parts == ()); see merge / resolve
    gap: float = 0.0    # merge gap used, so resolve() can re-merge the trusted parts the same way


def _conf(s: ObjSeries, a: float, b: float, c_int: float = 1.0, proxy: str | None = None) -> float:
    proxy = proxy or s.proxy
    m = (s.t >= a) & (s.t <= b)
    if m.sum() == 0:
        return 0.0
    half = (a + b) / 2
    c_trk = float(np.nanmedian(s.c_trk[m])) if np.isfinite(s.c_trk[m]).any() else 0.0
    left, right = m & (s.t <= half), m & (s.t >= half)
    U = np.isfinite(_src(s, proxy)) & (s.present if proxy == "area" else True) if proxy in ("size", "level", "area", "area3d") \
        else s.present
    c_obs = min(U[left].mean() if left.any() else 0.0, U[right].mean() if right.any() else 0.0)
    c_meas = float(np.nanmedian(s.c_meas[m])) if np.isfinite(s.c_meas[m]).any() else 0.0
    return float(min(c_trk, c_obs, c_meas, c_int))


def _conf_disc(s: ObjSeries, dsc, Ws: float) -> float:
    """Existence events: c_trk just before a vanish (just after an appearance), times the transition's c_meas."""
    if dsc.kind in ("vanish", "count_down"):
        m = (s.t >= dsc.t - Ws) & (s.t <= dsc.t) & s.present
    else:
        m = (s.t >= dsc.t) & (s.t <= dsc.t + Ws) & s.present
    if m.sum() == 0:
        m = (abs(s.t - dsc.t) <= Ws) & s.present
    if m.sum() == 0:
        return 0.0
    c_trk = float(np.nanmedian(s.c_trk[m])) if np.isfinite(s.c_trk[m]).any() else 0.0
    return float(min(c_trk, dsc.c_meas))


def rel_conf(s: ObjSeries, a: float, b: float) -> float:
    rs = s.active_rels(a, b)
    return min([r.c for r in rs]) if rs else 1.0


def q1_filter(s: ObjSeries, th: Thresholds, cfg: dict, proxy: str, use_relations: bool = True):
    """Measurement quality Q1 (plan §4.3): within 1 s, >= 3 direction changes with amplitude < θ -> U = 0;
    amplitude >= θ with confident tracking -> V5 (flicker-like recovery) candidates.
    Returns (filtered series, list of (t0, t1, amplitude_norm) candidates, number of Q1 noise segments)."""
    Ws = cfg["engine"]["windows"]["short"]
    src = _src(s, proxy)
    if len(s.t) < 4:
        return s, [], 0
    if self_active(th, s, proxy) and th.theta.get((th.key_mat(s.material), proxy, Ws)) is None:
        return s, [], 0                                  # v2: the within-video σ already models this jitter
    bad = np.zeros(len(s.t), bool)
    cands, nseg = [], 0
    for a in np.arange(s.t[0], s.t[-1] - 1.0 + 1e-9, 0.5):
        theta = theta_of(th, s, proxy, Ws, a, a + 1.0, use_relations)
        if theta is None:
            continue
        mm = (s.t >= a) & (s.t <= a + 1.0) & np.isfinite(src)
        y = src[mm]
        if len(y) < 4:
            continue
        ref = np.median(y) if proxy in RELATIVE else 1.0
        ref = ref if ref > 1e-9 else 1.0
        steps = np.diff(y) / ref
        d = np.sign(steps)
        nz = d != 0
        flips = int((d[nz][1:] != d[nz][:-1]).sum()) if nz.sum() > 1 else 0
        if flips < 3:
            continue
        amp = float((y.max() - y.min()) / ref)
        big = steps[np.abs(steps) >= theta]
        big_flips = int((np.sign(big[1:]) != np.sign(big[:-1])).sum()) if len(big) > 1 else 0
        if amp < theta:
            bad |= mm                                    # small oscillation: measurement noise -> U = 0
            nseg += 1
        elif big_flips >= 2 and np.nanmedian(s.c_trk[mm]) >= 0.5:
            cands.append((a, a + 1.0, amp - theta))       # repeated large changes: V5 (flicker) candidate
    if not bad.any():
        return s, cands, nseg
    q = s.q.copy()
    area = s.area.copy()
    if proxy == "area":
        area[bad] = np.nan
    else:
        q[bad] = np.nan
    return replace(s, q=q, area=area), cands, nseg


def _onset_time(s: ObjSeries, a: float, b: float, proxy: str) -> float:
    """First time inside [a, b] where the cumulative change from a reaches half of the window's change."""
    src = _src(s, proxy)
    m = np.where((s.t >= a) & (s.t <= b) & np.isfinite(src))[0]
    if len(m) < 2:
        return a
    c = src[m] - src[m[0]]
    tot = c[-1]
    if tot == 0:
        return a
    hit = np.where(np.sign(tot) * c >= abs(tot) / 2)[0]
    return float(s.t[m[hit[0]]]) if len(hit) else a


def _max_step_time(s: ObjSeries, a: float, b: float, proxy: str) -> float:
    src = _src(s, proxy)
    m = np.where((s.t >= a) & (s.t <= b) & np.isfinite(src))[0]
    if len(m) < 2:
        return a
    d = np.abs(np.diff(src[m]))
    return float(s.t[m[int(np.argmax(d)) + 1]])


def detect(s: ObjSeries, th: Thresholds, cfg: dict, use_relations=True, use_v6=True, proxy=None,
           material_semantics=True, role_free=False, q_variant: str | None = None) -> tuple[list[Event], list[float]]:
    """Run V1–V6 on one object. Returns (events, check-window confidences of this object)."""
    configure(cfg)
    proxy = proxy or s.proxy
    if q_variant and q_variant in s.alt:
        s = replace(s, q=s.alt[q_variant])              # e.g. 'nocam': rigid size without camera correction
    Ws, Wg = cfg["engine"]["windows"]["short"], cfg["engine"]["windows"]["long"]
    m = th.key_mat(s.material)
    if material_semantics and s.material in EXEMPT:
        return [], []                                   # out of scope: exempt, not "checked and normal"
    allowed = COVER.get(s.material, {"V1", "V2"}) if material_semantics else set(PATTERNS)
    cont = proxy in ("size", "level", "area", "area3d")
    s, q1_cands, _ = q1_filter(s, th, cfg, proxy, use_relations) if cont else (s, [], 0)
    slope_thr = th.slope.get((m, proxy))
    eps = th.eps_m.get((m, proxy))
    events, check_conf = [], []
    step = max(np.median(np.diff(s.t)) if len(s.t) > 1 else Ws, 1e-3)
    step = max(step, Ws / 4)

    for a in windows(s, Ws):                            # coverage: every non-overlapping W_s window
        check_conf.append(_conf(s, a, a + Ws, rel_conf(s, a, a + Ws), proxy) if cont else
                          float(np.nanmedian(s.c_trk[(s.t >= a) & (s.t <= a + Ws)])) if len(s.t) else 0.0)

    if cont:
        for W, pats in ((Ws, ("V1", "V2")), (Wg, ("V3", "V4"))):
            if not (set(pats) & allowed):
                continue
            for a in windows(s, W, step):
                if s.in_unknown_context(a, a + W):
                    continue
                d = norm_delta(s, a, a + W, W, slope_thr, proxy, eps)
                t_ch = _max_step_time(s, a, a + W, proxy) if W == Ws else _onset_time(s, a, a + W, proxy)
                lu = admissible(th, s, a, W, use_relations, proxy, t_ch, role_free=role_free)
                r = residual(d, lu)
                if not (np.isfinite(r) and r > 0):
                    continue
                if W == Ws:
                    pat = "V1" if d < lu[0] else "V2"
                    t_rep = _max_step_time(s, a, a + W, proxy)
                else:
                    mm = (s.t >= a) & (s.t <= a + W)
                    src = _src(s, proxy)
                    med = np.nanmedian(src[mm]) if mm.any() else np.nan
                    b = theil_sen(s.t[mm], src[mm] / (med if proxy in RELATIVE and med > 1e-9 else 1.0))
                    if slope_thr is None and self_active(th, s, proxy):
                        pat = "V3" if d < 0 else "V4"            # v2: the Δ over 1.5 s already exceeds k·σ
                    elif not np.isfinite(b) or slope_thr is None or abs(b) <= slope_thr:
                        continue
                    else:
                        pat = "V3" if b < 0 else "V4"
                    t_rep = a
                if pat not in allowed:
                    continue
                C = _conf(s, a, a + W, rel_conf(s, a, a + W), proxy)
                Z = z_score(th, (m, proxy, pat, W), r)
                if not np.isfinite(Z) and self_active(th, s, proxy) and th.self_k.get(W):
                    sig = lu[1] / th.self_k[W]                   # 𝒜 = [−kσ, kσ] here (no relation widened it)
                    Z = self_z(th, W, abs(d) / sig) if sig > 0 else np.nan
                events.append(Event(s.video_id, s.obj, s.material, pat, t_rep, a + W, r, Z, C, "continuous"))

    # discrete existence / count transitions (not passed through the residual)
    for dsc in s.disc:
        if not dsc.verified or dsc.explained:
            continue
        if material_semantics and s.material == "plume" and dsc.kind == "vanish":
            continue
        if s.in_unknown_context(dsc.t - Ws, dsc.t + Ws):
            continue
        pat = {"vanish": "V1", "appear": "V2", "count_up": "V2", "count_down": "V1"}[dsc.kind]
        if pat not in allowed:
            continue
        if use_relations:
            rs = [r_ for r_ in s.active_rels(dsc.t - Ws, dsc.t + Ws) if r_.t_s <= dsc.t]
            if any((r_.kind == "cut" and dsc.kind == "count_up") or
                   (r_.kind == "pour" and dsc.kind == "appear" and s.material.startswith("liquid") and r_.sign > 0) or
                   (r_.kind == "pour_ctx" and dsc.kind == "appear" and s.material.startswith("liquid")) or
                   (r_.kind == "wipe" and dsc.kind == "vanish" and s.material.startswith("liquid")) for r_ in rs):
                continue
        k, n = th.disc_rate.get((m, dsc.kind), (None, None))
        Z = float(-np.log10((k + 1) / (n + 1))) if k is not None else np.nan
        C = _conf_disc(s, dsc, Ws)
        events.append(Event(s.video_id, s.obj, s.material, pat, dsc.t, dsc.t_confirm, np.inf, Z, C, "discrete"))

    # V5: return to the pre-decrease amount after a V1/V3 event, via an increase candidate (r > 0)
    v5 = []
    if "V5" in allowed:
        for e in events:
            if e.pattern not in ("V1", "V3"):
                continue
            if e.source == "discrete":
                back = [d for d in s.disc if d.kind == "appear" and d.verified and d.t > e.t and d.transient]
                if back:
                    k, n = th.disc_rate.get((m, "appear"), (None, None))
                    Z = float(-np.log10((k + 1) / (n + 1))) if k is not None else np.nan
                    v5.append(Event(s.video_id, s.obj, s.material, "V5", back[0].t, back[0].t_confirm, np.inf, Z,
                                    min(e.C, _conf_disc(s, back[0], Ws)), "discrete"))
                continue
            if eps is None or not cont:
                continue
            src = _src(s, proxy)
            pre = q_ref(s, e.t, Ws, None, proxy, "before")
            if not np.isfinite(pre):
                continue
            later = np.where((s.t > e.t_confirm) & np.isfinite(src))[0]
            if not len(later):
                continue
            i_min = later[np.argmin(src[later])] if len(later) else None
            theta = theta_of(th, s, proxy, Ws, e.t, float(s.t[later[-1]]), use_relations)
            if theta is None:
                continue
            for i in later[later > i_min] if i_min is not None else []:
                rise = (src[i] - src[i_min]) / (pre if proxy in RELATIVE and pre > 1e-9 else 1.0)
                back_err = (src[i] - pre) / (pre if proxy in RELATIVE and pre > 1e-9 else 1.0)
                if rise > theta and abs(back_err) <= eps:
                    C = min(e.C, _conf(s, float(s.t[i_min]), float(s.t[i]), 1.0, proxy))
                    v5.append(Event(s.video_id, s.obj, s.material, "V5", float(s.t[i_min]), float(s.t[i]),
                                    rise - theta, e.Z, C, "continuous"))
                    break
        for (t0, t1, amp) in q1_cands:                   # Q1: large repeated changes with confident tracking
            C = _conf(s, t0, t1, rel_conf(s, t0, t1), proxy)
            v5.append(Event(s.video_id, s.obj, s.material, "V5", t0, t1, amp,
                            z_score(th, (m, proxy, "V1", Ws), amp), C, "q1"))
    events += v5

    # V6: expected state change mismatch (whole cause interval is one window, role-signed change)
    if use_v6 and use_relations and not role_free and proxy == "level" and "V6" in allowed:
        for rel in s.rels:
            spec = v6_spec(s, rel, th, cfg, proxy)
            if spec is None:
                continue
            (l, u), dbin = spec
            d = rel.sign * rel_delta(s, rel, cfg, proxy)
            r = residual(d, (l, u))
            if np.isfinite(r) and r > 0 and d < l:
                theta = th.theta.get((m, proxy, Wg))
                tags = ("reverse",) if theta is not None and d < -theta else ()
                C = _conf(s, rel.t_s, rel.t_e, rel.c, proxy)
                Z = z_score(th, (m, proxy, "V6", dbin, _role(rel)), r)
                events.append(Event(s.video_id, s.obj, s.material, "V6", rel.t_s, rel.t_e, r, Z, C, "continuous", tags))
    if use_v6 and use_relations and not role_free and proxy == "level" and "V6" in allowed \
            and self_active(th, s, proxy) and getattr(s, "ctx", {}).get("caption_pour"):
        k6 = th.self_k.get(Ws)
        for rel in s.rels:
            if v6_spec(s, rel, th, cfg, proxy) is not None:
                continue                                 # the dataset V6 rule already judges this pour
            spec = v6_self_spec(s, rel, th, cfg, proxy)
            if spec is None:
                continue
            sig, d = spec
            thr = k6 * sig
            if d <= thr:                                     # poured in, but the volume rose no more than noise
                r = thr - d
                tags = ("self",) + (("reverse",) if d < -thr else ())
                C = _conf(s, rel.t_s, rel.t_e, rel.c, proxy)
                events.append(Event(s.video_id, s.obj, s.material, "V6", rel.t_s, rel.t_e, r,
                                    self_z(th, Ws, k6 + r / sig), C, "continuous", tags))
    for i, e in enumerate(events):                       # reverse tag on V1/V3 inside a pour interval of the sink
        if e.pattern in ("V1", "V3") and any(r.kind == "pour" and r.sign > 0 for r in s.active_rels(e.t, e.t_confirm)):
            events[i] = replace(e, tags=tuple(sorted(set(e.tags) | {"reverse"})))
    return merge(events, cfg["engine"]["merge_gap_s"]), check_conf


def _role(rel) -> str:
    return "sink" if rel.sign > 0 else "source"


def v6_spec(s: ObjSeries, rel, th: Thresholds, cfg: dict, proxy: str):
    """𝒜_V6 = [δ_min(D, role), κD + θ] on the role-signed change σΔ_D, or None (Unknown) when the cause is too
    short, D is outside calibrated bins, a value is not calibrated, δ_min <= ε_M, or l > u."""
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


def v6_self_spec(s: ObjSeries, rel, th: Thresholds, cfg: dict, proxy: str):
    """v2 V6: (σ, change over the pour) for a detected pour into this object lasting ≥ v6_min_cause_s, or None.
    The change is the difference of 0.5 s medians on both sides (rel_delta), so its noise is the 0.5 s spread."""
    if rel.kind != "pour" or rel.sign <= 0 or (rel.t_e - rel.t_s) < cfg["interaction"]["v6_min_cause_s"]:
        return None
    Ws = cfg["engine"]["windows"]["short"]
    k6 = getattr(th, "self_k", {}).get(Ws)
    sig = self_sigma(th, s, proxy, Ws, (rel.t_s, rel.t_e))
    d = rel_delta(s, rel, cfg, proxy)
    if k6 is None or sig is None or not np.isfinite(d):
        return None
    return sig, d


def checkable(s: ObjSeries, th: Thresholds, cfg: dict, use_relations=True, use_v6=True, proxy=None,
              material_semantics=True) -> set:
    """Patterns that could actually be checked for this object (feature value −1 when never checkable)."""
    proxy = proxy or s.proxy
    if material_semantics and s.material in EXEMPT:
        return set()
    allowed = COVER.get(s.material, {"V1", "V2"}) if material_semantics else set(PATTERNS)
    Ws, Wg = cfg["engine"]["windows"]["short"], cfg["engine"]["windows"]["long"]
    m = th.key_mat(s.material)
    out = set()
    if proxy in ("size", "level", "area", "area3d"):
        for W, pats in ((Ws, ("V1", "V2")), (Wg, ("V3", "V4"))):
            if W == Wg and th.slope.get((m, proxy)) is None and not self_active(th, s, proxy):
                continue
            for a in windows(s, W):
                if not s.in_unknown_context(a, a + W) and admissible(th, s, a, W, use_relations, proxy) is not None \
                        and np.isfinite(norm_delta(s, a, a + W, W, None, proxy)):
                    out |= set(pats)
                    break
        if th.eps_m.get((m, proxy)) is not None and out & {"V1", "V3"}:
            out.add("V5")
    if s.present.any() or any(d.verified for d in s.disc):
        out |= {"V1", "V2"}
        if any(d.verified for d in s.disc):
            out.add("V5")
    if use_v6 and use_relations and proxy == "level" and self_active(th, s, proxy) \
            and getattr(s, "ctx", {}).get("caption_pour") \
            and any(v6_self_spec(s, rel, th, cfg, proxy) is not None for rel in s.rels):
        out.add("V6")
    if use_v6 and use_relations and proxy == "level":
        for rel in s.rels:
            if v6_spec(s, rel, th, cfg, proxy) is not None and \
                    np.isfinite(norm_delta(s, rel.t_s, rel.t_e, rel.t_e - rel.t_s, None, proxy)):
                out.add("V6")
                break
    return out & allowed


def duration_bin(D: float) -> str:
    return "2-3s" if D < 3 else ("3-5s" if D < 5 else "5s+")


def merge(events: list[Event], gap: float) -> list[Event]:
    """Merge same object & pattern events overlapping or closer than `gap`; start time, strongest Z.

    The merged event keeps its original windows in `parts`. Its own r / Z / C are those of the strongest-Z window
    and serve display only: anything that applies τ_C must go through `resolve` / `trusted`, which drop the
    windows with C < τ_C first and re-merge the rest. That equals filtering before merging at every τ_C, so a
    low-confidence strong window neither lends its Z to a trusted neighbour nor hides it (code review 12/06)."""
    out = []
    for e in sorted(events, key=lambda x: (x.obj, x.pattern, x.t)):
        if out and out[-1].obj == e.obj and out[-1].pattern == e.pattern and e.t - out[-1].t_confirm <= gap:
            prev = out[-1]
            parts = (prev.parts or (prev,)) + (e.parts or (e,))
            keep = max(parts, key=lambda x: np.nan_to_num(x.Z, nan=-1))     # first of equal Z = earliest
            out[-1] = Event(prev.video_id, prev.obj, prev.material, prev.pattern, min(prev.t, e.t),
                            max(prev.t_confirm, e.t_confirm), keep.r, keep.Z, keep.C, keep.source,
                            tuple(sorted(set(prev.tags) | set(e.tags))), parts, gap)
        else:
            out.append(e)
    return out


def _is_trusted(e: Event, tau_c: float) -> bool:
    return e.C >= tau_c and np.isfinite(e.Z)


def resolve(events: list[Event], tau_c: float) -> tuple[list[Event], list[Event]]:
    """(trusted, untrusted) events at τ_C. A merged event is split into its windows; windows with C ≥ τ_C and a
    finite Z are re-merged among themselves (same gap), the rest likewise, so the result does not depend on the
    order of filtering and merging."""
    tr, un = [], []
    for e in events:
        if not e.parts:
            (tr if _is_trusted(e, tau_c) else un).append(e)
            continue
        tr += merge([p for p in e.parts if _is_trusted(p, tau_c)], e.gap)
        un += merge([p for p in e.parts if not _is_trusted(p, tau_c)], e.gap)
    return tr, un


def trusted(events: list[Event], tau_c: float) -> list[Event]:
    """Events usable at τ_C (see resolve). Every consumer that thresholds C uses this."""
    return resolve(events, tau_c)[0]


def _flat(x):
    if len(x) and isinstance(x[0], (list, tuple, np.ndarray)):
        return [v for sub in x for v in sub]
    return list(x)


def video_score(events: list[Event], check_conf, tau_c: float, mode: str = "max") -> tuple[float, dict]:
    """max Z over trusted events (ablations: mean of top 3, event count); 0 if trusted windows exist but no
    trusted event; NaN = Unknown. check_conf may be flat or per object."""
    per_obj = check_conf if (len(check_conf) and isinstance(check_conf[0], (list, tuple, np.ndarray))) else [check_conf]
    flat = _flat(check_conf)
    trusted_windows = [c for c in flat if c >= tau_c]
    cov = dict(n_windows=len(flat), n_trusted=len(trusted_windows), n_obj=len(per_obj),
               n_obj_trusted=sum(1 for o in per_obj if any(c >= tau_c for c in o)))
    if not trusted_windows:
        return np.nan, cov
    ev = sorted([e.Z for e in trusted(events, tau_c)], reverse=True)
    if not ev:
        return 0.0, cov
    if mode == "top3":
        return float(np.mean(ev[:3])), cov
    if mode == "count":
        return float(len(ev)), cov
    return float(ev[0]), cov
