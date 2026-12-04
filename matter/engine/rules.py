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
from .core import detect, video_score, checkable
from .series import ObjSeries

VARIANTS = {
    "R-agn":     dict(proxy="area", pooled_material=True, use_relations=False, use_v6=False, material_semantics=False),
    "R-mat-obs": dict(proxy=None, pooled_material=True, use_relations=False, use_v6=False, material_semantics=False),
    "R-mat":     dict(proxy=None, pooled_material=False, use_relations=False, use_v6=False, material_semantics=True),
    "R-full":    dict(proxy=None, pooled_material=False, use_relations=True, use_v6=True, material_semantics=True),
}


def run_variant(name: str, series_by_video: dict, th, cfg: dict, tau_c: float):
    v = VARIANTS[name]
    out = {}
    for vid, objs in series_by_video.items():
        evs, conf, chk = [], [], set()
        for s in objs:
            e, c = detect(s, th, cfg, use_relations=v["use_relations"], use_v6=v["use_v6"],
                          proxy=v["proxy"], material_semantics=v["material_semantics"])
            evs += e
            conf += c
            chk |= checkable(s, th, cfg, v["use_relations"], v["use_v6"], v["proxy"])
        score, cov = video_score(evs, conf, tau_c)
        out[vid] = dict(score=score, events=evs, coverage=cov, checkable=chk)
    return out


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
