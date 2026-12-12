"""Pilot models, evaluation and logging (plan v3, 12/12). Everything here is CPU and operates on the candidate table
built by scripts/62_pilot_context.py. No test split is ever read: callers pass dev (train+val) tables only.

Models (same candidate set, scene folds):
  rule_v1b        v1b-LIKE approximation of the hard verifier, re-implemented from the candidate features (no learning;
                  not the v1b engine itself, audit I-26)
  history_only    diagonal Gaussian on pre-event history features, CN-train normals only
  v2_cvp          v2 conditional visibility model: L2 logistic p(v_{t+1} | one-step features) on CN-train steps
  diag_gauss / shrink_gauss / gmm   context density p(C | explained, type) on CN-train normals only
  supervised      L2 logistic violation vs CN-normal on the same features (diagnostic control)
  missing_only    supervised logistic on the missingness bits only
  type_len_only   supervised logistic on kind + run length + gap length only
Scores: higher = more like a violation. Density models return -log p; 'cal' versions map each type's score to its
percentile among fold-train CN normals so D/A/R are comparable.
"""
from __future__ import annotations
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .context import FEATURES, GROUPS, MISSING_BITS, STEP_FEATURES, ORACLE_FEATURES, ORACLE_GROUPS

HISTORY = ["run_len_pre", "speed_pre", "area_ref", "n_same_noun_alive"]
TYPES = ["D", "A", "R"]


# ---------------------------------------------------------------- rule baseline
def rule_v1b(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """ok (bool) and a continuous score (1 - strongest explanation) for ranking."""
    occ = np.maximum(df.ov_at.values, df.ov_post_mean.values)
    edge = (df.border_dist.values < 0.05) & (df.outward_motion.values > 0)
    found = (df.reseg_max.values >= 0.5) & (df.reseg_missing.values == 0)
    short = df.run_len_pre.values < 0.5
    ok = (occ < 0.3) & ~edge & ~found & ~short
    score = 1.0 - np.maximum.reduce([occ, np.where(found, df.reseg_max.values, 0), edge.astype(float) * 0.9,
                                     short.astype(float) * 0.8])
    return ok, score


# ---------------------------------------------------------------- logistic with iteration logging
def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def fit_logistic(X, y, w=None, C=1.0, log=None, seed=0):
    """L2 logistic regression via L-BFGS (scipy) with per-iteration objective logging. Returns (coef, intercept, info)."""
    from scipy.optimize import minimize
    n, d = X.shape
    w = np.ones(n) if w is None else w
    lam = 1.0 / (C * n)
    hist = []

    def f(theta):
        b, a = theta[-1], theta[:-1]
        z = X @ a + b
        p = _sigmoid(z)
        # exact log-loss via logaddexp (audit I-22): log(1+e^z) - y z
        nll = np.sum(w * (np.logaddexp(0.0, z) - y * z)) / w.sum()
        obj = nll + 0.5 * lam * np.sum(a * a) * n / w.sum()
        g = X.T @ (w * (p - y)) / w.sum() + lam * a * n / w.sum()
        gb = np.sum(w * (p - y)) / w.sum()
        return obj, np.concatenate([g, [gb]])

    def cb(theta):
        obj, g = f(theta)
        hist.append(dict(iteration=len(hist), objective=float(obj), grad_norm=float(np.linalg.norm(g)),
                         param_norm=float(np.linalg.norm(theta))))
        if log is not None:
            log.append(hist[-1])

    rng = np.random.default_rng(seed)
    theta0 = rng.normal(0, 1e-3, d + 1)
    t0 = time.time()
    res = minimize(f, theta0, jac=True, method="L-BFGS-B", callback=cb, options=dict(maxiter=500))
    info = dict(converged=bool(res.success), n_iter=int(res.nit), objective_init=float(f(theta0)[0]),
                objective_final=float(res.fun), seconds=time.time() - t0, message=str(res.message))
    return res.x[:-1], float(res.x[-1]), info


# ---------------------------------------------------------------- density models
class Gauss:
    def __init__(self, kind="diag", seed=0):
        self.kind, self.seed, self.mu, self.cov, self.prec, self.logdet, self.gmm = kind, seed, None, None, None, None, None

    def fit(self, X):
        self.mu = X.mean(0)
        if self.kind == "diag":
            var = X.var(0) + 1e-3
            self.prec, self.logdet = np.diag(1 / var), float(np.sum(np.log(var)))
        elif self.kind == "shrink":
            from sklearn.covariance import LedoitWolf
            lw = LedoitWolf().fit(X)
            self.cov = lw.covariance_ + 1e-4 * np.eye(X.shape[1])
            self.prec, self.logdet = np.linalg.inv(self.cov), float(np.linalg.slogdet(self.cov)[1])
            self.shrinkage = float(lw.shrinkage_)
        elif self.kind == "gmm":
            from sklearn.mixture import GaussianMixture
            k = 2 if len(X) >= 300 else 1
            self.gmm = GaussianMixture(k, covariance_type="full", reg_covar=1e-3, random_state=self.seed).fit(X)
        return self

    def nll(self, X):
        if self.gmm is not None:
            return -self.gmm.score_samples(X)
        d = X - self.mu
        return 0.5 * np.einsum("ij,jk,ik->i", d, self.prec, d) + 0.5 * self.logdet + 0.5 * X.shape[1] * np.log(2 * np.pi)

    def state(self):
        return dict(kind=self.kind, mu=self.mu, cov=self.cov, prec=self.prec, logdet=self.logdet,
                    gmm=self.gmm)                         # sklearn estimator pickles with joblib as is


# ---------------------------------------------------------------- the model wrapper (fit / score / save / load)
class PilotModel:
    def __init__(self, name: str, features: list[str], seed: int = 0, C: float = 1.0, normal_set: str = "cn"):
        """normal_set (audit I-07): 'cn' = negatives are CN-video normals only (density/history/v2 always CN);
        'cn+p' = supervised heads also use the weak normal(P/HN) rows."""
        self.name, self.features, self.seed, self.C, self.normal_set = name, list(features), seed, C, normal_set
        self.mean = self.sd = None
        self.per_type: dict = {}
        self.coef = self.intercept = None
        self.cal: dict = {}
        self.log: list = []
        self.info: dict = {}

    # --- preprocessing: NaN -> 0 BEFORE standardisation (bits carry missingness); mean/sd from the first rows seen by
    # fit (density models: CN normals of the fold-train set; supervised heads: all their training rows), audit I-27
    def _X(self, df):
        X = df[self.features].to_numpy(np.float64)
        X = np.nan_to_num(X, nan=0.0)
        if self.mean is None:
            self.mean, self.sd = X.mean(0), np.maximum(X.std(0), 0.05)   # floor: features constant in CN-train
        return np.clip((X - self.mean) / self.sd, -10, 10)

    def fit(self, df_train: pd.DataFrame, labels_train: np.ndarray | None = None, step_train: np.ndarray | None = None):
        t0 = time.time()
        if self.name == "rule_v1b":
            pass
        elif self.name in ("diag_gauss", "shrink_gauss", "gmm", "history_only"):
            normals = df_train[(df_train.label.values == "normal") & (df_train.subset.values == "CN")]   # CN only (I-07)
            X = self._X(normals)
            kind = {"diag_gauss": "diag", "shrink_gauss": "shrink", "gmm": "gmm", "history_only": "diag"}[self.name]
            for ty in TYPES:
                m = normals.kind.values == ty
                if m.sum() >= 20:
                    self.per_type[ty] = Gauss(kind, self.seed).fit(X[m])
            self.per_type["*"] = Gauss(kind, self.seed).fit(X)          # fallback for rare types
            # calibration (audit I-14): per-type median/MAD of train-normal NLL -> robust z (rank preserving; the
            # earlier ECDF tied every outlier at 1.0)
            for ty, g in self.per_type.items():
                m = (normals.kind.values == ty) if ty != "*" else np.ones(len(normals), bool)
                nl = g.nll(X[m])
                med = float(np.median(nl))
                mad = float(np.median(np.abs(nl - med))) * 1.4826
                self.cal[ty] = (med, max(mad, 1e-6))
        elif self.name == "v2_cvp":
            assert step_train is not None
            # step columns: [vid_idx, track, t, v_t, v_t+1, feats...]
            Xs, ys = step_train[:, 5:], step_train[:, 4]
            self.mean, self.sd = Xs.mean(0), np.maximum(Xs.std(0), 0.05)
            self.coef, self.intercept, self.info = fit_logistic((Xs - self.mean) / self.sd, ys, C=self.C, log=self.log,
                                                                seed=self.seed)
        else:                                           # supervised variants
            assert labels_train is not None
            keep = np.isin(labels_train, ["violation", "normal"])
            if self.normal_set == "cn":                 # I-07: weak normal(P/HN) rows out unless asked for
                keep &= (labels_train == "violation") | (df_train.subset.values == "CN")
            X = self._X(df_train[keep])
            y = (labels_train[keep] == "violation").astype(float)
            w = np.where(y == 1, 0.5 / max(y.mean(), 1e-6), 0.5 / max(1 - y.mean(), 1e-6))
            self.coef, self.intercept, self.info = fit_logistic(X, y, w=w, C=self.C, log=self.log, seed=self.seed)
        self.info["fit_seconds"] = time.time() - t0
        return self

    def score(self, df: pd.DataFrame, step: np.ndarray | None = None, calibrated=True) -> np.ndarray:
        if self.name == "rule_v1b":
            return rule_v1b(df)[1]
        if self.name == "v2_cvp":
            return self._score_cvp(df, step)
        X = self._X(df)
        if self.coef is not None:
            return X @ self.coef + self.intercept
        s = np.zeros(len(df))
        keys = np.array([ty if ty in self.per_type else "*" for ty in df.kind.values], object)
        for key in set(keys):
            m = keys == key
            val = self.per_type[key].nll(X[m])
            med, mad = self.cal[key]
            s[m] = (val - med) / mad if calibrated else val
        return s

    def _score_cvp(self, df, step):
        """-log p(observed transition) at the candidate step. step rows: [vid_idx, track, t, v_t, v_t+1, feats];
        df needs vid_idx, track, t_native, kind."""
        if step is None or len(step) == 0:
            return np.zeros(len(df))
        key = {(int(r[0]), int(r[1]), int(r[2])): r for r in step}
        out = np.zeros(len(df))
        for i, c in enumerate(df.itertuples()):
            fr = int(round(c.t_native))
            r = key.get((int(c.vid_idx), int(c.track), fr - 1 if c.kind != "R" else fr))
            if r is None:
                continue
            x = np.clip((r[5:] - self.mean) / self.sd, -10, 10)
            p1 = _sigmoid(float(x @ self.coef + self.intercept))
            obs = r[4] if c.kind != "R" else 0.0            # R: still absent after release
            out[i] = -np.log(max(p1 if obs == 1 else 1 - p1, 1e-9))
        return out

    # --- persistence
    def save(self, path: Path, extra: dict | None = None):
        import joblib
        d = dict(name=self.name, features=self.features, seed=self.seed, C=self.C, normal_set=self.normal_set, mean=self.mean, sd=self.sd,
                 per_type={k: g.state() for k, g in self.per_type.items()}, coef=self.coef, intercept=self.intercept,
                 cal=self.cal, info=self.info, log=self.log, extra=extra or {})
        joblib.dump(d, path)

    @classmethod
    def load(cls, path: Path):
        import joblib
        d = joblib.load(path)
        m = cls(d["name"], d["features"], d["seed"], d["C"], d.get("normal_set", "cn"))
        m.extra = d.get("extra", {})
        m.mean, m.sd, m.coef, m.intercept, m.cal, m.info, m.log = d["mean"], d["sd"], d["coef"], d["intercept"], d["cal"], d["info"], d["log"]
        for k, st in d["per_type"].items():
            g = Gauss(st["kind"])
            g.mu, g.cov, g.prec, g.logdet = st["mu"], st["cov"], st["prec"], st["logdet"]
            g.gmm = st["gmm"]
            m.per_type[k] = g
        return m


# ---------------------------------------------------------------- metrics
def auroc(y, s):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y); s = np.asarray(s)
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")


def ap(y, s):
    from sklearn.metrics import average_precision_score
    y = np.asarray(y); s = np.asarray(s)
    return float(average_precision_score(y, s)) if y.sum() > 0 else float("nan")


def brier_ece(y, p, bins=10):
    y = np.asarray(y, float); p = np.clip(np.asarray(p, float), 0, 1)
    b = float(np.mean((p - y) ** 2))
    e, edges = 0.0, np.linspace(0, 1, bins + 1)
    for i in range(bins):
        m = (p >= edges[i]) & (p < edges[i + 1] + (i == bins - 1))
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return b, float(e)


def tau_fp_per_video(scores: np.ndarray, video_ids: np.ndarray, fp_per_video: float = 0.1, n_videos: int | None = None) -> float:
    """Threshold such that the mean number of candidates above it per video = fp_per_video. n_videos (audit I-11):
    the number of videos in the set INCLUDING those without candidates; default = videos present in video_ids."""
    n_vid = max(int(n_videos) if n_videos else len(np.unique(video_ids)), 1)
    k = int(np.floor(fp_per_video * n_vid))
    s = np.sort(scores)[::-1]
    return float(s[k]) if k < len(s) else float(s[-1] - 1e-9) if len(s) else 0.0


def tau_inner_oof(make_fit, tr: pd.DataFrame, fp_per_video: float = 0.1, k: int = 3, seed: int = 0,
                  n_cn_videos: int | None = None, steps_tr=None, reps: int = 3) -> float:
    """audit I-08: tau from OUT-OF-FOLD scores of the fold-train CN candidates. make_fit(df_inner_train) -> fitted
    model; the fold-train set is split by scene into k inner folds (repeated `reps` times with different splits and
    the OOF scores pooled), every CN candidate is scored by models that did not see its scene, and tau is the score
    giving fp_per_video on the pooled OOF CN scores."""
    if "scene" not in tr:
        tr = tr.assign(scene=tr.video_id)
    cn = (tr.subset.values == "CN")
    pooled, pooled_vid = [], []
    for rep in range(reps):
        rng = np.random.default_rng(seed + 1000 * rep)
        scenes = np.array(sorted(tr.scene.unique()))
        rng.shuffle(scenes)
        oof = np.full(len(tr), np.nan)
        for part in np.array_split(scenes, k):
            va_m = tr.scene.isin(set(part)).values
            if not (va_m & cn).any() or (~va_m).sum() < 20:
                continue
            m = make_fit(tr[~va_m].reset_index(drop=True))
            if m.name == "v2_cvp":
                continue
            oof[va_m & cn] = m.score(tr[va_m & cn].reset_index(drop=True), None)
        ok = cn & np.isfinite(oof)
        pooled.append(oof[ok]); pooled_vid.append(np.char.add(tr.video_id.values[ok].astype(str), f"#{rep}"))
    if not pooled or not sum(len(x) for x in pooled):
        return float("nan")
    n_vid = (n_cn_videos if n_cn_videos else len(np.unique(tr.video_id.values[cn]))) * len(pooled)
    return tau_fp_per_video(np.concatenate(pooled), np.concatenate(pooled_vid), fp_per_video, n_videos=n_vid)


def cn_normal(df: pd.DataFrame) -> np.ndarray:
    """The normal class of the core metrics: CN-video normals; on the oracle table only its hard controls (real
    visibility transitions, neg_type cn_hard). cn_easy / p_weak are reported apart (oracle_metrics)."""
    m = (df.label.values == "normal") & (df.subset.values == "CN")
    return m & (df.neg_type.values == "cn_hard") if "neg_type" in df else m


def oracle_metrics(df: pd.DataFrame, s: np.ndarray) -> dict:
    """GT-time-conditioned extras: AUROC against each control type, and AUROC with the visibility transition held
    fixed (transition_within_0_5s = 1: violations vs cn_hard rows; = 0: violations vs cn_easy rows without a
    transition; auroc_transition_matched = the two strata pooled by their number of violation/normal pairs)."""
    viol, out = df.label.values == "violation", {}
    for nt in ("cn_easy", "p_weak"):
        m = viol | (df.neg_type.values == nt)
        out[f"auroc_viol_vs_{nt}"] = auroc(viol[m], s[m])
        out[f"n_{nt}"] = int((df.neg_type.values == nt).sum())
    num = den = 0.0
    for tr_, nt in ((1, "cn_hard"), (0, "cn_easy")):
        st = df.transition_within_0_5s.values == tr_
        m = st & (viol | (df.neg_type.values == nt))
        a, w = auroc(viol[m], s[m]), float((viol & m).sum() * (~viol & m).sum())
        out[f"auroc_transition{tr_}"], out[f"n_viol_transition{tr_}"] = a, int((viol & st).sum())
        if np.isfinite(a):
            num, den = num + a * w, den + w
    out["auroc_transition_matched"] = num / den if den else float("nan")
    return out


def candidate_metrics(df: pd.DataFrame, s: np.ndarray, tau: float) -> dict:
    lab = df.label.values
    out = {}
    viol, norm_cn = lab == "violation", cn_normal(df)
    norm_p = (lab == "normal") & (df.subset.values != "CN")
    out["n_violation"], out["n_normal_cn"], out["n_normal_p"], out["n_unknown"] = int(viol.sum()), int(norm_cn.sum()), int(norm_p.sum()), int((lab == "unknown").sum())
    m = viol | norm_cn
    out["auroc_viol_vs_cn"] = auroc(viol[m], s[m]) if m.sum() else float("nan")
    out["ap_viol_vs_cn"] = ap(viol[m], s[m]) if m.sum() else float("nan")
    m2 = viol | norm_p
    out["auroc_viol_vs_normalP"] = auroc(viol[m2], s[m2]) if m2.sum() else float("nan")
    out["recall_viol_at_tau"] = float((s[viol] > tau).mean()) if viol.any() else float("nan")
    for cause in ["occlusion_return", "occlusion_noreturn", "exit", "carried", "tracker_miss", "container", "other"]:
        mc = norm_cn & (df.cause.values == cause)
        out[f"fp_rate_{cause}"] = float((s[mc] > tau).mean()) if mc.any() else float("nan")
        out[f"n_{cause}"] = int(mc.sum())
        mm = viol | mc
        out[f"auroc_viol_vs_{cause}"] = auroc(viol[mm], s[mm]) if mc.any() and viol.any() else float("nan")
    return out


def event_metrics(df: pd.DataFrame, s: np.ndarray, tau: float, gts: dict, V: pd.DataFrame = None, tol=0.5,
                  syn: dict | None = None, n_videos: dict | None = None) -> dict:
    """Event level on videos with expert times (P) plus FP/video on CN and HN. syn: noun -> synonym group.
    gts must hold EVERY evaluated video with expert events (also those without candidates; audit I-12) and
    n_videos = {"CN": n, "HN": n} the number of evaluated CN/HN videos including those without candidates (I-11)."""
    out = {}
    syn = syn or {}
    n_videos = n_videos or {}
    df = df.assign(score=s)
    vids_gt = [v for v in gts if v in set(df.video_id)]
    # joint AP: rank all candidates of GT videos; TP = first candidate matching each GT (noun+time+kind by label);
    # the denominator counts every expert event, also in videos without candidates
    sub = df[df.video_id.isin(vids_gt)].sort_values("score", ascending=False)
    n_gt = sum(len(v) for v in gts.values())
    tp, seen = [], set()
    for c in sub.itertuples():
        if c.label == "violation" and (c.video_id, c.gt_idx) not in seen:
            seen.add((c.video_id, c.gt_idx)); tp.append(1)
        else:
            tp.append(0)
    tp = np.array(tp)
    if n_gt and len(tp):
        prec = np.cumsum(tp) / np.arange(1, len(tp) + 1)
        rec = np.cumsum(tp) / n_gt
        out["joint_ap"] = float(np.sum(prec * tp) / n_gt)
        out["joint_recall_at_tau"] = float(rec[(sub.score.values > tau).sum() - 1]) if (sub.score.values > tau).any() else 0.0
    else:
        out["joint_ap"], out["joint_recall_at_tau"] = float("nan"), float("nan")
    out["n_gt_events"] = int(n_gt)
    # coverage and candidate recall
    cov, crec, hits, hits_tv, cond_n, cond_h = 0, 0, 0, 0, 0, 0
    for v in vids_gt:
        d = df[df.video_id == v]
        nouns = set(d.prompt_norm.values)
        groups = set(d.prompt_group.values)
        for gi, (t0, t1, pats, gnouns) in enumerate(gts[v]):
            if not gnouns or (gnouns & nouns) or ({syn.get(g, g) for g in gnouns} & groups):
                cov += 1
            if ((d.label.values == "violation") & (d.gt_idx.values == gi)).any():
                crec += 1
        if len(d):
            top = d.iloc[int(np.argmax(d.score.values))]
            hit = any((t0 - tol) <= top.t_c <= (t1 + tol) for (t0, t1, _, _) in gts[v])
            hit_tv = any((t0 - tol) <= top.t_v <= (t1 + tol) for (t0, t1, _, _) in gts[v])
            hits += hit; hits_tv += hit_tv
            if top.score > tau:
                cond_n += 1; cond_h += hit
    n_v = max(sum(bool(g) for g in gts.values()), 1)      # a GT video without candidates is a miss (cf. I-12)
    out["object_coverage"] = cov / max(n_gt, 1)
    out["candidate_recall"] = crec / max(n_gt, 1)
    out["temporal_hit_tc"] = hits / n_v
    out["temporal_hit_tv"] = hits_tv / n_v
    out["conditional_hit"] = cond_h / max(cond_n, 1)
    out["n_flagged"] = cond_n
    for sub_name in ("CN", "HN"):
        d = df[df.subset == sub_name]
        nv = int(n_videos.get(sub_name) or d.video_id.nunique())
        out[f"fp_per_video_{sub_name}"] = float((d.score.values > tau).sum() / nv) if nv else float("nan")
        out[f"n_videos_{sub_name}"] = nv
    return out


def paired_scene_bootstrap(df: pd.DataFrame, s_a: np.ndarray, s_b: np.ndarray, fn, n=500, seed=0):
    """audit I-15: CI of fn(model a) - fn(model b) on the SAME scene resamples. Returns (mean, lo, hi, p_b_ge_a)."""
    rng = np.random.default_rng(seed)
    scenes = df.scene.unique()
    idx_by = {sc: np.where(df.scene.values == sc)[0] for sc in scenes}
    vals = []
    for _ in range(n):
        pick = rng.choice(scenes, len(scenes), replace=True)
        idx = np.concatenate([idx_by[p] for p in pick])
        try:
            vals.append(fn(df.iloc[idx], s_a[idx]) - fn(df.iloc[idx], s_b[idx]))
        except Exception:
            continue
    vals = np.array([v for v in vals if np.isfinite(v)])
    if not len(vals):
        return (np.nan, np.nan, np.nan, np.nan)
    return (float(vals.mean()), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)), float((vals <= 0).mean()))


def scene_bootstrap(df: pd.DataFrame, s: np.ndarray, fn, n=500, seed=0, scenes=None, with_copies=False):
    """fn(df_sub, s_sub) -> float; resample scenes with replacement. scenes: all evaluated scenes (also those without
    candidates). with_copies: repeated scenes get distinct video ids '<id>#<copy>' and df_sub.attrs['picks'] lists the
    drawn scenes, so event-level metrics do not count a repeated violation as a duplicate false positive."""
    rng = np.random.default_rng(seed)
    scenes = df.scene.unique() if scenes is None else np.asarray(scenes)
    idx_by = {sc: np.where(df.scene.values == sc)[0] for sc in scenes}
    vals = []
    for _ in range(n):
        pick = rng.choice(scenes, len(scenes), replace=True)
        idx = np.concatenate([idx_by[p] for p in pick])
        dd = df.iloc[idx]
        if with_copies:                                   # a scene drawn twice = two different sets of videos
            copy = np.repeat(np.arange(len(pick)), [len(idx_by[p]) for p in pick])
            dd = dd.assign(video_id=[f"{v}#{c}" for v, c in zip(dd.video_id.values, copy)])
            dd.attrs["picks"] = list(pick)
        try:
            vals.append(fn(dd, s[idx]))
        except Exception:
            continue
    vals = np.array([v for v in vals if np.isfinite(v)])
    return (float(np.nanmean(vals)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if len(vals) else (np.nan, np.nan, np.nan)


# ---------------------------------------------------------------- shuffle control
def shuffle_groups(df: pd.DataFrame, groups: list[str], seed=0, group_map: dict | None = None) -> pd.DataFrame:
    """Permute the columns of the given context groups across candidates within strata (kind x generator)."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    cols = [f for g in groups for f in (group_map or GROUPS)[g]]
    for (_, _), idx in df.groupby(["kind", "model"]).indices.items():
        perm = rng.permutation(idx)
        out.iloc[idx, [out.columns.get_loc(c) for c in cols]] = df.iloc[perm][cols].to_numpy()
    return out


# ---------------------------------------------------------------- logging helpers
def write_log(dir_: Path, config: dict, metrics_rows: list[dict], summary: dict):
    dir_.mkdir(parents=True, exist_ok=True)
    (dir_ / "config.json").write_text(json.dumps(config, indent=1, default=str))
    pd.DataFrame(metrics_rows if metrics_rows else [dict(note="no iterative optimisation")]).to_csv(dir_ / "metrics.csv", index=False)
    (dir_ / "summary.json").write_text(json.dumps(summary, indent=1, default=str))


# ---------------------------------------------------------------- v3.1 additions (12/12 02:50): MLP head, evidence
# reliability (no learning), selective metrics, feature -> source-model map
SOURCE = {
    "moge": ["occ3d_front", "occ3d_depth_diff", "depth_missing"],
    "raft": ["flow_out_pre", "rel_flow_occ", "flow_mag_pre", "cam_flow", "flow_missing"],
    "recheck": ["reseg_max", "reseg_missing"],
    "link": ["relinked_near"],
}
SOURCE["sam"] = [f for f in FEATURES if f not in sum(SOURCE.values(), [])]

# DINOv2 candidate features (scripts/69_dino_context.py, GPU; absent in the base pilot)
DINO_FEATURES = ["dino_sim_post_mean", "dino_sim_post_max", "dino_sim_pre", "dino_sim_reloc", "dino_sim_same_noun",
                 "dino_drift_pre", "dino_missing"]
SOURCE["dino"] = DINO_FEATURES
BASE35 = [f for f in FEATURES if f not in SOURCE["raft"]]
FEATURE_SETS = {"base35": BASE35, "base+raft": FEATURES, "base+dino": BASE35 + DINO_FEATURES,
                "base+raft+dino": FEATURES + DINO_FEATURES}


# the same four sets on the GT-time-conditioned table (its own feature schema)
_ORACLE_BASE = [f for f in ORACLE_FEATURES if f not in SOURCE["raft"]]
ORACLE_FEATURE_SETS = {"base": _ORACLE_BASE, "base+raft": ORACLE_FEATURES, "base+dino": _ORACLE_BASE + DINO_FEATURES,
                       "base+raft+dino": ORACLE_FEATURES + DINO_FEATURES}


class MLPHead:
    """One hidden layer (32, GELU), BCE with class weights, AdamW, early stop on inner-val BCE (10% of training
    scenes). Logs per-epoch train/val BCE, AUROC. Saves state in the PilotModel dict (weights as numpy)."""

    def __init__(self, d, hidden=32, seed=0, lr=1e-2, wd=1e-3, epochs=200, patience=20):
        import torch
        torch.manual_seed(seed)
        self.torch = torch
        self.net = torch.nn.Sequential(torch.nn.Linear(d, hidden), torch.nn.GELU(), torch.nn.Linear(hidden, 1))
        self.lr, self.wd, self.epochs, self.patience = lr, wd, epochs, patience
        self.log, self.info = [], {}

    def fit(self, X, y, w, Xv, yv):
        T = self.torch
        X, y, w = T.tensor(X, dtype=T.float32), T.tensor(y, dtype=T.float32), T.tensor(w, dtype=T.float32)
        Xv, yv = T.tensor(Xv, dtype=T.float32), T.tensor(yv, dtype=T.float32)
        opt = T.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        best, best_state, bad, t0 = np.inf, None, 0, time.time()
        for ep in range(self.epochs):
            self.net.train(); opt.zero_grad()
            lg = self.net(X).squeeze(-1)
            loss = (w * T.nn.functional.binary_cross_entropy_with_logits(lg, y, reduction="none")).sum() / w.sum()
            loss.backward()
            gn = float(T.nn.utils.clip_grad_norm_(self.net.parameters(), 1e9))
            opt.step()
            self.net.eval()
            with T.no_grad():
                tr_bce = float(T.nn.functional.binary_cross_entropy_with_logits(self.net(X).squeeze(-1), y))
                lv = self.net(Xv).squeeze(-1)
                va_bce = float(T.nn.functional.binary_cross_entropy_with_logits(lv, yv)) if len(yv) else np.nan
            self.log.append(dict(epoch=ep, objective_train=float(loss.detach()), common_train=tr_bce, common_val=va_bce,
                                 train_auroc=auroc(y.numpy(), lg.detach().numpy()), val_auroc=auroc(yv.numpy(), lv.numpy()) if len(yv) else np.nan,
                                 grad_norm=gn, param_norm=float(sum(p.norm() ** 2 for p in self.net.parameters()) ** 0.5), lr=self.lr))
            if np.isfinite(va_bce) and va_bce < best - 1e-5:
                best, bad, best_ep = va_bce, 0, ep
                best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.info = dict(best_epoch=int(best_ep) if best_state is not None else ep, best_val_bce=float(best),
                         last_epoch=ep, seconds=time.time() - t0, converged=bool(bad >= self.patience))
        return self

    def predict(self, X):
        with self.torch.no_grad():
            return self.net(self.torch.tensor(X, dtype=self.torch.float32)).squeeze(-1).numpy()

    def state(self):
        return {k: v.numpy() for k, v in self.net.state_dict().items()}

    def load_state(self, st):
        self.net.load_state_dict({k: self.torch.tensor(v) for k, v in st.items()})


def _fit_mlp(self: PilotModel, df_train, labels_train):
    keep = np.isin(labels_train, ["violation", "normal"])
    if self.normal_set == "cn":                          # same negatives as the logistic head (I-07 covered only that one)
        keep &= (labels_train == "violation") | (df_train.subset.values == "CN")
    d = df_train[keep]
    y = (labels_train[keep] == "violation").astype(float)
    rng = np.random.default_rng(self.seed)
    scenes = np.array(sorted(d.scene.unique())); rng.shuffle(scenes)
    inner = set(scenes[: max(1, len(scenes) // 10)])
    iv = d.scene.isin(inner).values
    X = self._X(d)
    w = np.where(y == 1, 0.5 / max(y.mean(), 1e-6), 0.5 / max(1 - y.mean(), 1e-6))
    self.mlp = MLPHead(X.shape[1], seed=self.seed).fit(X[~iv], y[~iv], w[~iv], X[iv], y[iv])
    self.log, self.info = self.mlp.log, self.mlp.info
    return self


_orig_fit, _orig_score, _orig_save, _orig_load = PilotModel.fit, PilotModel.score, PilotModel.save, PilotModel.load


def _fit(self, df_train, labels_train=None, step_train=None):
    t0 = time.time()
    if self.name == "mlp":
        _fit_mlp(self, df_train, labels_train)
        self.info["fit_seconds"] = time.time() - t0
        return self
    return _orig_fit(self, df_train, labels_train, step_train)


def _score(self, df, step=None, calibrated=True):
    if self.name == "mlp":
        return self.mlp.predict(self._X(df))
    return _orig_score(self, df, step, calibrated)


def _save(self, path, extra=None):
    import joblib
    _orig_save(self, path, extra)
    if self.name == "mlp":
        d = joblib.load(path); d["mlp_state"] = self.mlp.state(); d["mlp_hidden"] = 32; joblib.dump(d, path)


def _load(cls, path):
    import joblib
    m = _orig_load.__func__(cls, path)
    d = joblib.load(path)
    if d["name"] == "mlp":
        m.mlp = MLPHead(len(m.features), hidden=d.get("mlp_hidden", 32), seed=m.seed)
        m.mlp.load_state(d["mlp_state"])
    return m


PilotModel.fit, PilotModel.score, PilotModel.save, PilotModel.load = _fit, _score, _save, classmethod(_load)


def evidence_reliability(df: pd.DataFrame) -> np.ndarray:
    """Fixed, non-learned reliability of the evidence behind a candidate (0..1): share of context sources observed,
    plus tracking stability. Used for selective evaluation (abstention), never as a class."""
    # audit I-09: "no occluder" is evidence (the signature of an unexplained vanishing), not missing evidence.
    # depth counts only when an occluder exists; hand_missing (a video property) is out.
    occ = 1 - df.occluder_missing.values
    depth_ok = np.where(occ == 1, 1 - df.depth_missing.values, 1.0)
    if "reseg_missing" not in df:
        # oracle table: re-segmentation and run length are undefined without a transition -> observed share of the
        # better-covered side of t* instead of run length
        sup = np.maximum(df.vis_pre_frac.values, df.vis_post_frac.values)
        return np.mean([depth_ok, 1 - df.flow_missing.values, (df.n_same_noun_alive.values == 0).astype(float),
                        np.clip(sup / 0.5, 0, 1)], axis=0)
    parts = [depth_ok, 1 - df.reseg_missing.values, 1 - df.flow_missing.values,
             (df.n_same_noun_alive.values == 0).astype(float), np.clip(df.run_len_pre.values / 0.5, 0, 1)]
    return np.mean(parts, axis=0)


def selective_metrics(df: pd.DataFrame, s: np.ndarray, r: np.ndarray, tau: float, fractions=(0.0, 0.1, 0.2, 0.3)) -> dict:
    """Abstain on the least reliable fraction; report coverage, AUROC, violation recall, FP rate and selective risk
    (error rate at tau among covered labelled candidates)."""
    out = {}
    lab = df.label.values
    labelled = (lab == "violation") | cn_normal(df)
    order = np.argsort(r)
    for q in fractions:
        n_ab = int(q * len(df))
        keep = np.ones(len(df), bool); keep[order[:n_ab]] = False
        m = keep & labelled
        y = (lab[m] == "violation").astype(int)
        pred = (s[m] > tau).astype(int)
        n_viol_all = int((lab == "violation").sum())
        out[f"abstain_{int(q * 100)}_coverage"] = float(keep.mean())
        out[f"abstain_{int(q * 100)}_auroc"] = auroc(y, s[m]) if len(np.unique(y)) == 2 else np.nan
        # audit I-10: recall over ALL violations (an abstained violation is a miss), plus the covered-only version
        out[f"abstain_{int(q * 100)}_viol_recall"] = float(pred[y == 1].sum() / n_viol_all) if n_viol_all else np.nan
        out[f"abstain_{int(q * 100)}_viol_recall_covered"] = float(pred[y == 1].mean()) if (y == 1).any() else np.nan
        out[f"abstain_{int(q * 100)}_fp_rate"] = float(pred[y == 0].mean()) if (y == 0).any() else np.nan
        out[f"abstain_{int(q * 100)}_risk"] = float((pred != y).mean()) if len(y) else np.nan
    return out


def evidence_record(row: pd.Series) -> dict:
    """Human-readable evidence for one row (no decision): which explanations the context supports. Quantities that are
    undefined for the row's table (oracle rows have no re-segmentation / return time) are None."""
    def g(c, conv=float):
        return conv(row[c]) if c in row.index and pd.notna(row[c]) else None
    return dict(
        occlusion=dict(overlap_at=g("ov_at"), nearer_surface=g("occ3d_front", bool), approaching=g("occluder_approach"),
                       depth_observed=not bool(row.depth_missing)),
        frame_exit=dict(border_dist=g("border_dist"), outward_motion=g("outward_motion")),
        relocation=dict(same_noun_started_nearby=g("same_noun_start_post", bool), dist=g("same_noun_start_dist")),
        interaction=dict(hand_overlap_pre=g("hand_ov_pre"), co_motion=g("comotion"), in_container=g("container_pre", bool)),
        tracking=dict(reseg_found=None if row.get("reseg_missing", 1) else g("reseg_max"), same_noun_overlap=g("same_noun_overlap_gap", bool),
                      relinked=g("relinked_near", bool)),
        post=dict(returned=g("returns_post", bool), t_return=g("t_return"), free_space=g("free_post"), visible_share=g("vis_post_frac")),
        reliability=float(evidence_reliability(pd.DataFrame([row]))[0]),
    )


def contributions(model: "PilotModel", df: pd.DataFrame) -> tuple[np.ndarray, str]:
    """Per-feature contribution to the logit, (n, d), and its name: coef x z (exact for the logistic head) or
    gradient x input at the row (first-order, MLP; integrated gradients are NOT implemented)."""
    Z = model._X(df)
    if model.name == "mlp":
        T = model.mlp.torch
        x = T.tensor(Z, dtype=T.float32, requires_grad=True)
        model.mlp.net(x).sum().backward()
        return (x.grad * x).detach().numpy(), "gradient x input"
    assert model.coef is not None, "no per-feature contribution for density / rule models"
    return Z * model.coef, "coef x z"
