"""Video-level metrics, operating point, event matching and scene bootstrap (plan §5.2, v3.12)."""
from __future__ import annotations
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve


# ------------------------------------------------------------------ video level
def auroc(y, s):
    y, s = np.asarray(y), np.asarray(s, float)
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else np.nan


def ap(y, s):
    """Average precision as scikit-learn defines it (reported as 'AP', not trapezoidal AUPRC)."""
    y, s = np.asarray(y), np.asarray(s, float)
    return float(average_precision_score(y, s)) if y.sum() > 0 else np.nan


def threshold_at_fpr(scores_neg, target_fpr=0.10):
    """Smallest real score threshold t with mean(neg >= t) <= target (CN validation). Ties are not split;
    if even the top score exceeds the target, returns +inf (no positives)."""
    s = np.asarray(scores_neg, float)
    s = s[np.isfinite(s)]
    ok = [t for t in np.unique(s) if (s >= t).mean() <= target_fpr]
    return float(min(ok)) if ok else float("inf")


def operating_point(y, s, subset, thr):
    """TPR(P), FPR(CN), FPR(HN), FPR(HN+CN) and balanced accuracy at a fixed threshold."""
    y, s, subset = np.asarray(y), np.asarray(s, float), np.asarray(subset)
    pred = s >= thr
    def rate(mask):
        return float(pred[mask].mean()) if mask.any() else np.nan
    tpr = rate(y == 1)
    fpr_all = rate(y == 0)
    return dict(threshold=thr, TPR=tpr, FPR_CN=rate((y == 0) & (subset == "CN")),
                FPR_HN=rate((y == 0) & (subset == "HN")), FPR_neg=fpr_all,
                BA=(tpr + (1 - fpr_all)) / 2 if np.isfinite(tpr) and np.isfinite(fpr_all) else np.nan)


def tpr_at_fpr_curve(y, s, target=0.10):
    """ROC summary on the test curve: TPR at the largest real threshold with FPR <= target (no tie splitting)."""
    fpr, tpr, _ = roc_curve(np.asarray(y), np.asarray(s, float))
    ok = fpr <= target + 1e-12
    return float(tpr[ok].max()) if ok.any() else 0.0


def unknown_as_zero(s):
    s = np.asarray(s, float).copy()
    s[~np.isfinite(s)] = 0.0
    return s


# ------------------------------------------------------------------ event level (E5)
def match_events(gt: list[dict], pred: list[dict], tol=0.5, level="time"):
    """Maximum one-to-one matching; ties broken by smallest total time error.

    gt/pred items: dict(video_id, t, pattern=None, obj_cat=None).
    level: time | time+pattern | time+object. GT without the needed field is 'unevaluable'.
    Returns dict(TP, FP, FN, P, R, F1, unevaluable).
    """
    need = {"time": None, "time+pattern": "pattern", "time+object": "obj_cat"}[level]
    unevaluable = [g for g in gt if need and not g.get(need)]
    gt = [g for g in gt if not need or g.get(need)]
    TP = 0
    dts, pairs = [], []                               # matched |time error| (12/08 §10.2 B1) and the pairs
    vids = {g["video_id"] for g in gt} | {p["video_id"] for p in pred}
    for v in vids:
        G = [g for g in gt if g["video_id"] == v]
        Pp = [p for p in pred if p["video_id"] == v]
        if not G or not Pp:
            continue
        BIG = 1e6
        cost = np.full((len(G), len(Pp)), BIG)
        for i, g in enumerate(G):
            for j, p in enumerate(Pp):
                dt = abs(g["t"] - p["t"])
                if dt <= tol and (need is None or g.get(need) == p.get(need)):
                    cost[i, j] = dt      # admissible pairs cost their time error
        # maximise #matches first: admissible pairs get cost dt - BIG/2 (always preferred to non-matches)
        c2 = np.where(cost < BIG, cost - BIG / 2, 0.0)
        r, c = linear_sum_assignment(c2)
        TP += int(sum(cost[i, j] < BIG for i, j in zip(r, c)))
        for i, j in zip(r, c):
            if cost[i, j] < BIG:
                dts.append(float(cost[i, j]))
                pairs.append(dict(video_id=v, t_gt=float(G[i]["t"]), t_pred=float(Pp[j]["t"]),
                                  pattern_gt=G[i].get("pattern"), pattern_pred=Pp[j].get("pattern"),
                                  obj_pred=Pp[j].get("obj_cat")))
    FP = len(pred) - TP
    FN = len(gt) - TP
    P = TP / (TP + FP) if TP + FP else np.nan
    R = TP / (TP + FN) if TP + FN else np.nan
    F1 = 2 * P * R / (P + R) if P and R and np.isfinite(P) and np.isfinite(R) and P + R > 0 else (0.0 if TP == 0 and (TP + FP) and (TP + FN) else np.nan)
    return dict(TP=TP, FP=FP, FN=FN, P=P, R=R, F1=F1, unevaluable=len(unevaluable),
                n_matched=TP, N_gt=len(gt), matched=f"{TP}/{len(gt)}",
                median_abs_dt=float(np.median(dts)) if dts else None,
                p90_abs_dt=float(np.quantile(dts, 0.9)) if dts else None, pairs=pairs)


# ------------------------------------------------------------------ scene bootstrap
def scene_bootstrap(metric, y, scores: dict, scenes, n_boot=2000, seed=0):
    """CI of metric for each model and of paired differences, resampling *source scenes*.

    scores: name -> array (one array per model) or name -> list of arrays (one per seed: per-seed metric,
    then averaged over seeds within each resample; scores are never averaged before the metric).
    """
    rng = np.random.default_rng(seed)
    y, scenes = np.asarray(y), np.asarray(scenes)
    uniq = np.unique(scenes)
    idx_of = {u: np.where(scenes == u)[0] for u in uniq}

    def val(name, idx):
        s = scores[name]
        arrs = s if isinstance(s, list) else [s]
        return float(np.nanmean([metric(y[idx], np.asarray(a)[idx]) for a in arrs]))

    names = list(scores)
    boots = {n: [] for n in names}
    for _ in range(n_boot):
        pick = rng.choice(uniq, len(uniq), replace=True)
        idx = np.concatenate([idx_of[p] for p in pick])
        for n in names:
            boots[n].append(val(n, idx))
    full = np.arange(len(y))
    res = {n: dict(est=val(n, full), lo=float(np.nanquantile(boots[n], .025)), hi=float(np.nanquantile(boots[n], .975)))
           for n in names}
    diffs = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            d = np.asarray(boots[a]) - np.asarray(boots[b])
            lo, hi = float(np.nanquantile(d, .025)), float(np.nanquantile(d, .975))
            verdict = "supports" if lo > 0 else ("degradation" if hi < 0 else "not shown")
            diffs[(a, b)] = dict(est=res[a]["est"] - res[b]["est"], lo=lo, hi=hi, reading=verdict)
    return res, diffs
