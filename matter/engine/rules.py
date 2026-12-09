"""Rule engines: ablation ladder R-agn -> R-mat-obs -> R-mat -> R-full, and the PVBench-derived R-pvb.

Each ladder step changes one factor (plan §5.1):
  R-agn     : one material-agnostic proxy (2D mask area) and pooled thresholds; no interactions
  R-mat-obs : + material-specific proxies (rigid a³, liquid h/H; existence otherwise), thresholds pooled over materials
  R-mat     : + material-specific thresholds and material semantics (e.g. dispersing plume is normal)
  R-full    : + interaction-conditioned admissible change 𝒜 and pour V6 (MATTER)
R-pvb reproduces PVBench's public code (KSZG-11/PVBench @ 2fe76a9):
  R09 single-object scale: CV of the 2D bbox diagonal of the top-5 objects (peak area >= 0.5%), max over objects,
      scored with thresholds [0.05, 0.10, 0.20, 0.40] (1–5, lower CV better), no camera compensation
  R21 object permanence (default path): per-frame object count of masks with area > 10 px, violations for
      abrupt jumps (|Δcount| >= 2), deviation runs from the mode, permanent change, sliding-window spread,
      active-track change and ID switches; score = max(1, 5 − #violations), no occlusion checks
"""
from __future__ import annotations
import numpy as np
from .core import detect, video_score, checkable, q1_filter, z_is_capped, EXEMPT
from .series import ObjSeries

VARIANTS = {
    "R-agn":     dict(proxy="area", pooled_material=True, use_relations=False, use_v6=False, material_semantics=False),
    "R-mat-obs": dict(proxy=None, pooled_material=True, use_relations=False, use_v6=False, material_semantics=False),
    "R-mat":     dict(proxy=None, pooled_material=False, use_relations=False, use_v6=False, material_semantics=True),
    "R-full":    dict(proxy=None, pooled_material=False, use_relations=True, use_v6=True, material_semantics=True),
    # prereg §17 (12/09): R-full keeping only its existence events V1 / V2 (val: the only rules with trusted events)
    "R-exist":   dict(proxy=None, pooled_material=False, use_relations=True, use_v6=True, material_semantics=True,
                      exist_only=True),
    # M4 item ablations (plan §5.3): remove one factor from R-full at a time
    "abl-nomat":     dict(proxy=None, pooled_material=True, use_relations=True, use_v6=True, material_semantics=False),
    "abl-noI":       dict(proxy=None, pooled_material=False, use_relations=True, use_v6=False, material_semantics=True,
                          role_free=True),
    "abl-noV6":      dict(proxy=None, pooled_material=False, use_relations=True, use_v6=False, material_semantics=True),
    "abl-nocam":     dict(proxy=None, pooled_material=False, use_relations=True, use_v6=True, material_semantics=True,
                          q_variant="nocam"),
}
# calibration family used by each variant (scripts/06_calibrate.py); R-agn's α is chosen on validation
FAMILY = {"R-agn": "agn", "R-agn-strict": "agn_strict", "R-agn-loose": "agn_loose", "R-mat-obs": "pooled",
          "R-mat": "mat", "R-full": "mat", "R-exist": "mat", "abl-nomat": "pooled", "abl-noI": "mat", "abl-noV6": "mat",
          "abl-nocam": "mat_nocam"}
# R-agn-strict / -loose (diagnostic, plan §5.1): same as R-agn with a fixed low / high θ
AGN_FIXED_ALPHA = {"agn_strict": 0.10, "agn_loose": 0.001}
AGN_ALPHA_GRID = (0.001, 0.005, 0.01, 0.05, 0.10)


def base_variant(name: str) -> str:
    name = name.replace("-cnhn", "")                  # G1: same engine, secondary θ (CN+HN train) family
    return "R-agn" if name.startswith("R-agn") else name


def run_objects(objs, th, cfg, name: str, tau_c: float | None = None):
    """Engine on all objects of one video -> (events, check_conf per object, checkable set, #Q1 segments, #exempt)."""
    v = VARIANTS[base_variant(name)]
    evs, conf, chk, q1, exempt = [], [], set(), 0, 0
    for s in objs:
        if v["material_semantics"] and s.material in EXEMPT:
            exempt += 1
            continue
        e, c = detect(s, th, cfg, use_relations=v["use_relations"], use_v6=v["use_v6"],
                      proxy=v["proxy"], material_semantics=v["material_semantics"],
                      role_free=v.get("role_free", False), q_variant=v.get("q_variant"))
        if v.get("exist_only"):
            e = [x for x in e if x.source == "discrete" and x.pattern in ("V1", "V2")]
        evs += e
        conf.append(c)
        chk |= checkable(s, th, cfg, v["use_relations"], v["use_v6"], v["proxy"], v["material_semantics"])
        proxy = v["proxy"] or s.proxy
        if proxy in ("size", "level", "area", "area3d"):
            q1 += q1_filter(s, th, cfg, proxy, v["use_relations"])[2]
    return evs, conf, chk, q1, exempt


def run_variant(name: str, series_by_video: dict, th, cfg: dict, tau_c: float, mode: str = "max"):
    out = {}
    for vid, objs in series_by_video.items():
        evs, conf, chk, q1, exempt = run_objects(objs, th, cfg, name)
        score, cov = video_score(evs, conf, tau_c, mode)
        cov.update(exempt=exempt)
        out[vid] = dict(score=score, events=evs, coverage=cov, checkable=chk, check_conf=conf, q1_segments=q1)
    return out


def z_tie_rate(events, th) -> float:
    """Share of continuous events whose Z sits at the cap log10(n+1), i.e. r beyond every normal window of its
    key (plan §4.3: report the tie rate; within one indicator events are ordered by r). Discrete events excluded."""
    caps = {}
    for k, v in th.null.items():
        caps.setdefault(k[2] if len(k) > 2 else None, set()).add(round(float(np.log10(len(v) + 1)), 9))
    cont = [e for e in events if np.isfinite(e.r) and np.isfinite(e.Z)]
    if not cont:
        return 0.0
    return float(np.mean([round(float(e.Z), 9) in caps.get(e.pattern, set()) for e in cont]))


# ------------------------------------------------------------------ R-pvb-cal (PVBench-style checks on MATTER data)
def pvb_cal_scores(objs, counts: dict, th_cal: dict) -> dict:
    """PVBench-style checks computed on MATTER measurements with data-calibrated thresholds (plan §5.1):
    size check = coefficient of variation of rigid q (a³, depth-corrected) per object; count check = number of
    frames where a name's count N_k(t) jumps by >= 1 with U^N = 1. Each is turned into an exceedance score
    relative to the CN-train (1−α) quantile stored in th_cal. Returns dict(score, cv, jumps)."""
    cvs = [float(np.nanstd(o.q) / max(np.nanmean(o.q), 1e-9)) for o in objs
           if o.material == "rigid" and np.isfinite(o.q).sum() >= 3]
    cv = max(cvs) if cvs else np.nan
    jumps = 0
    for name, (N, UN) in (counts or {}).items():
        N = np.asarray(N, float)
        ok = np.asarray(UN, bool)
        d = np.abs(np.diff(N)) >= 1
        jumps = max(jumps, int((d & ok[1:] & ok[:-1]).sum()))
    parts = []
    if np.isfinite(cv) and th_cal.get("cv"):
        parts.append(cv / th_cal["cv"])
    if th_cal.get("jumps") is not None:
        parts.append(jumps / max(th_cal["jumps"], 1))
    return dict(score=float(max(parts)) if parts else np.nan, cv=cv, jumps=jumps)


def calibrate_pvb_cal(cn_data: dict, alpha: float = 0.01) -> dict:
    cvs, js = [], []
    for d in cn_data.values():
        r = pvb_cal_scores(d["objs"], d.get("counts", {}), {})
        if np.isfinite(r["cv"]):
            cvs.append(r["cv"])
        js.append(r["jumps"])
    return dict(cv=float(np.quantile(cvs, 1 - alpha)) if cvs else None,
                jumps=float(np.quantile(js, 1 - alpha)) if js else None)


# ------------------------------------------------------------------ PVBench-derived baseline
R09_TH = [0.05, 0.10, 0.20, 0.40]


def score_lower_better(x: float, th=R09_TH) -> int:
    for i, t in enumerate(th):
        if x < t:
            return 5 - i
    return 1


def pvb_r09(boxes_px: list[np.ndarray], frame_area: float) -> dict:
    """boxes_px: per object [T,4] xyxy in pixels (NaN when absent)."""
    objs = []
    for b in boxes_px:
        ok = np.all(np.isfinite(b), 1)
        if ok.sum() < 3:
            continue
        w, h = b[ok, 2] - b[ok, 0], b[ok, 3] - b[ok, 1]
        good = (w > 1) & (h > 1)
        if not good.any():
            continue
        if (w[good] * h[good]).max() >= 0.005 * frame_area:
            objs.append((float((w[good] * h[good]).max()), np.sqrt(w[good] ** 2 + h[good] ** 2)))
    if not objs:
        return dict(status="skipped", cv=np.nan, score=np.nan)
    objs.sort(key=lambda x: -x[0])
    cvs = [float(d.std() / (d.mean() + 1e-8)) for _, d in objs[:5] if len(d) >= 3]
    cv = max(cvs) if cvs else np.nan
    return dict(status="ok", cv=cv, score=score_lower_better(cv) if np.isfinite(cv) else np.nan)


def pvb_r21(areas_px: np.ndarray, id_switches: int = 0) -> dict:
    """areas_px: [N_obj, T] mask area in pixels (0 when absent)."""
    if areas_px.size == 0:
        return dict(score=np.nan, violations=0)
    N, T = areas_px.shape
    counts = (areas_px > 10).sum(0).astype(int)
    viol = 0
    diffs = np.abs(np.diff(counts.astype(float)))
    if (diffs >= 2).any():
        viol += 1
    mode = int(np.bincount(np.clip(counts, 0, 20)).argmax())
    if (counts != mode).mean() > 0.1 and mode > 0:
        runs, cur = [], None
        for t in range(T):
            if counts[t] != mode:
                cur = t if cur is None else cur
            else:
                if cur is not None and t - cur >= 3:
                    runs.append((cur, t))
                cur = None
        if cur is not None and T - cur >= 3:
            runs.append((cur, T))
        if runs:
            viol += 1
    if T >= 4:
        half = T // 2
        if abs(np.median(counts[:half]) - np.median(counts[half:])) >= 1:
            viol += 1
    if T >= 6:
        w = min(5, T // 2)
        if max(int(counts[t:t + w].max() - counts[t:t + w].min()) for t in range(T - w + 1)) >= 2:
            viol += 1
    active = (areas_px > 0).sum(0)
    if T >= 4 and abs(np.median(active[:T // 2]) - np.median(active[T // 2:])) >= 1:
        viol += 1
    total = viol + (1 if id_switches > 0 else 0)
    return dict(score=5 if total == 0 else max(1, 5 - total), violations=total, counts=counts)


def pvb_video_score(r09: dict, r21: dict) -> float:
    """Continuous violation score for AUROC: (5 − R09) + (5 − R21), CV as tie-breaker. NaN if both skipped."""
    parts = [5 - x for x in (r09.get("score"), r21.get("score")) if x is not None and np.isfinite(x)]
    if not parts:
        return np.nan
    tie = r09.get("cv", 0.0)
    return float(sum(parts) + (0.0 if not np.isfinite(tie) else min(tie, 1.0) * 1e-3))
