"""Root-cause audit (12/11): why does the MATTER vector add so little to VideoMAE?  CPU only, read only.

Uses train and val only. Every table is filtered to train/val video ids right after loading; test rows of the
score files are dropped before anything is computed. Nothing existing is overwritten: all outputs go to
<results>/rca_1211/ (one CSV per analysis + summary.md with the key numbers). Each section runs in its own
try-block, so a missing input skips that section and says so in summary.md.

  python scripts/48_rca.py $S paths.work=./work_v1b                 # the v1b run (final rule R-exist)
  python scripts/48_rca.py $S paths.work=./work_v1b --quick         # 1 seed, 200 bootstrap (a first look)

Sections (numbers follow the request of 12/11):
  2 data      label composition, pattern / material mix, generators, HN categories, statement times, caption
              coverage of the expert's object, 16-frame sampling vs expert times
  3 percep    tracks, success, occlusion, unknown, ID switches, existence-candidate reasons, by subset
  4 rules     per rule: AUROC (E1/E2/E3), unknown rate, AUROC on evaluable videos; per pattern x material:
              share of P / HN / CN videos with a trusted event, recall on P videos labelled with that pattern
  5 features  41-d vector: per-dimension stats, missing (-1) share, AUROC (train, val), correlation, by generator,
              missingness vs label / generator; MATTER-only classifiers (LR, MLP, gradient boosting),
              observability-only, Raw-q+ only, rule scores
  6 shortcut  generator-only, view-only, duration-only, caption-only (TF-IDF) baselines; baseline AUROC per
              generator; within-scene pair accuracy
  7 fusion    same head, same optimiser, 3 seeds: video only / MATTER only / concat (paper) / balanced /
              residual / concat with shuffled MATTER; train and val AUROC, early stopping on val and a fixed
              epoch count; branch norms, gradient x input share, branch zeroing; train(cf) vs val shift
  8 complem.  baseline vs MATTER vs ours on val: correct/incorrect groups at the rule's false-alarm rate,
              group profiles, how many MATTER-only hits ours recovers, rank correlation, either-correct oracle
  9 stats     scene-paired bootstrap of AUROC / AUPRC differences (E1-E3, RAVE), seed spread, threshold
              metrics at a val-chosen threshold (optimistic), score direction, ID alignment, scene leaks,
              cross-fit fold independence
"""
from __future__ import annotations
import json
import pickle
import traceback
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from _common import parser, setup, videos, wd, load_all_series, EVAL_SUBSETS

PATTERNS = ["V1", "V2", "V3", "V4", "V5", "V6"]
MATS = ["rigid", "liquid", "deformable"]
FEAT41 = ([f"log1p_n_{p}_{m}" for p in PATTERNS for m in MATS] + [f"maxZ_{p}" for p in PATTERNS]
          + ["top_Z", "top_t_rel", "top_rigid", "top_liquid", "top_deformable"]
          + ["ctx_none", "ctx_pour", "ctx_wipe", "ctx_cut"]
          + ["q_track_success", "q_occlusion", "q_q1_segments", "q_unknown_ratio", "q_bg_fail", "q_mean_Cwin"]
          + ["cov_obj_trusted", "cov_win_trusted"])
OBS_IDX = list(range(29, 41)) + list(range(18, 24))      # context + quality + coverage + maxZ (−1 = never checkable)
TASKS = {"E1 P vs CN": ("P", ["CN"]), "E2 P vs HN": ("P", ["HN"]), "E3 P vs HN+CN": ("P", ["HN", "CN"])}


# ----------------------------------------------------------------------------------------------- helpers
def auc(y, s):
    from sklearn.metrics import roc_auc_score
    y, s = np.asarray(y), np.asarray(s, float)
    ok = np.isfinite(s)
    if ok.sum() < 3 or len(np.unique(y[ok])) < 2:
        return np.nan
    return float(roc_auc_score(y[ok], s[ok]))


def ap(y, s):
    from sklearn.metrics import average_precision_score
    y, s = np.asarray(y), np.asarray(s, float)
    return float(average_precision_score(y, np.nan_to_num(s, nan=-1e9))) if len(np.unique(y)) == 2 else np.nan


def u0(s):
    s = np.asarray(s, float)
    return np.where(np.isfinite(s), s, 0.0)


def scene_paired_boot(y, a, b, scenes, metric=auc, n=2000, seed=0):
    """Difference metric(a) − metric(b) with whole scenes resampled; percentile 95% interval."""
    y, a, b, scenes = map(np.asarray, (y, a, b, scenes))
    d0 = metric(y, a) - metric(y, b)
    us = np.unique(scenes)
    idx = {s: np.where(scenes == s)[0] for s in us}
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        pick = np.concatenate([idx[s] for s in rng.choice(us, len(us))])
        if len(np.unique(y[pick])) < 2:
            continue
        out.append(metric(y[pick], a[pick]) - metric(y[pick], b[pick]))
    lo, hi = np.percentile(out, [2.5, 97.5]) if out else (np.nan, np.nan)
    return d0, lo, hi, float(np.mean(np.asarray(out) > 0)) if out else np.nan


def task_frame(D, task):
    pos, negs = TASKS[task]
    m = D.subset.isin([pos] + negs)
    return D[m], (D.subset[m] == pos).to_numpy(int)


def thr_at_fpr(neg, fpr):
    neg = np.sort(np.asarray(neg, float))
    if not len(neg):
        return np.inf
    k = int(np.floor((1 - fpr) * len(neg)))
    return neg[min(k, len(neg) - 1)] + 1e-12


class Out:
    def __init__(self, d: Path):
        self.d = d
        d.mkdir(parents=True, exist_ok=True)
        self.lines = []

    def csv(self, df: pd.DataFrame, name: str):
        df.to_csv(self.d / f"{name}.csv", index=False)
        return df

    def say(self, *x):
        s = " ".join(str(t) for t in x)
        print(s, flush=True)
        self.lines.append(s)

    def table(self, df: pd.DataFrame, title: str, n=40):
        self.say(f"\n**{title}**\n")
        if not len(df):
            self.say("(empty)")
            return
        try:
            self.say(df.head(n).to_markdown(index=False, floatfmt=".3f"))
        except ImportError:                                  # tabulate missing: plain text table
            self.say("```\n" + df.head(n).to_string(index=False, float_format=lambda x: f"{x:.3f}") + "\n```")

    def write(self):
        (self.d / "summary.md").write_text("\n".join(self.lines) + "\n")


def section(out: Out, name: str, fn, *args):
    out.say(f"\n## {name}\n")
    try:
        fn(out, *args)
    except Exception as e:                                   # keep going; the report says what is missing
        out.say(f"SKIPPED ({type(e).__name__}: {e})")
        (out.d / f"error_{name.split()[0]}.txt").write_text(traceback.format_exc())


# ----------------------------------------------------------------------------------------------- loading
class Ctx:
    pass


def load(cfg, a) -> Ctx:
    c = Ctx()
    c.cfg, c.a = cfg, a
    V = videos(cfg)
    c.Vall = V[V.split.isin(["train", "val"])].copy()              # never test
    c.V = c.Vall[c.Vall.subset.isin(EVAL_SUBSETS)].copy()
    c.V["y"] = (c.V.subset == "P").astype(int)
    c.ids = set(c.V.video_id)
    c.R = wd(cfg, "results")
    c.F = wd(cfg, "features")
    sf = Path(cfg["paths"]["work"]) / "statements_llm.pkl"
    c.S = pd.read_pickle(sf) if sf.exists() else None
    if c.S is not None:
        c.S = c.S[c.S.video_id.isin(set(c.Vall.video_id))]
    c.series = None
    return c


def get_series(c):
    if c.series is None:
        c.series = load_all_series(c.cfg, list(c.V.video_id))
    return c.series


def rule_scores(c):
    f = c.R / "rule_scores.pkl"
    T = pd.read_pickle(f)
    T = T[T.video_id.isin(c.ids)]
    return T


def fusion_scores(c):
    f = c.R / "fusion_scores_e3_cf.pkl"
    T = pd.read_pickle(f)
    T = T[(T.split == "val") & T.video_id.isin(c.ids)]               # the file also holds test rows: dropped here
    return T.groupby(["model", "video_id"]).score.mean().unstack(0)


def feats(c, key="matter"):
    z = np.load(c.F / "rule_features.npz", allow_pickle=True)
    ids = z["ids"]
    keep = np.array([i in c.ids for i in ids])
    return pd.DataFrame(z[key][keep], index=ids[keep])


def vfeats(c, tag):
    f = c.F / f"videomae_e3{tag}.npz"
    z = np.load(f, allow_pickle=True)
    keep = np.array([i in c.ids for i in z["ids"]])
    return pd.DataFrame(z["v"][keep], index=z["ids"][keep])


# ----------------------------------------------------------------------------------------------- 2 data
def s_data(out: Out, c: Ctx):
    from matter.eval import rave as RV
    V = c.Vall
    out.table(pd.crosstab(V.subset, V.split, margins=True).reset_index(), "videos by subset and split (train/val)")
    E = c.V
    out.table(pd.crosstab(E.model, E.subset, margins=True).reset_index(), "generator x subset (evaluated: P/HN/CN)")
    gen = E.groupby("model").y.agg(["size", "mean"]).reset_index().rename(columns={"mean": "P_share"})
    out.csv(gen, "data_generator_prevalence")
    P = E[E.subset == "P"]
    mat = Counter(m for x in P.get("materials_llm", pd.Series(dtype=str)).fillna("") for m in str(x).split("|") if m)
    pat = Counter(p for x in P.get("patterns_llm", pd.Series(dtype=str)).fillna("") for p in str(x).split("|") if p)
    nP = len(P)
    t = pd.DataFrame([dict(kind="material", label=k, videos=v, share_of_P=v / nP) for k, v in mat.most_common()] +
                     [dict(kind="pattern", label=k, videos=v, share_of_P=v / nP) for k, v in sorted(pat.items())])
    out.table(out.csv(t, "data_P_materials_patterns"), f"P videos (n={nP}): materials and patterns (a video can have several)")
    rv = RV.rave_mask(P)
    only_rigid_exist = P[rv]
    scope = dict(P_total=nP, RAVE_rigid_V1V2=int(rv.sum()),
                 rigid_any=int(P.materials_llm.fillna("").str.contains("rigid").sum()),
                 liquid_any=int(P.materials_llm.fillna("").str.contains("liquid").sum()),
                 no_material=int((P.materials_llm.fillna("") == "").sum()))
    out.say("MATTER scope among P (train+val):", json.dumps(scope))
    HN = E[E.subset == "HN"]
    if "glitch_category" in HN:
        out.table(HN.glitch_category.value_counts().rename_axis("HN glitch category").reset_index(name="videos"),
                  "what the E2/E3 negatives (HN) contain")
    if c.S is not None:
        S = c.S[c.S.video_id.isin(set(P.video_id))]
        yes = S[S.llm_conservation.astype(str).str.lower().eq("yes")]
        tt = [RV.parse_times(str(s)) for s in yes.statement]
        out.say(f"P conservation sentences: {len(yes)}; with a time: {np.mean([len(x) > 0 for x in tt]):.3f}; "
                f"mean sentences per P video {yes.groupby('video_id').size().mean():.2f}; "
                f"P videos with >= 2 conservation sentences {np.mean(yes.groupby('video_id').size() >= 2):.3f}")
        cap = dict(zip(E.video_id, E.caption.fillna("").str.lower()))
        rows = []
        for r in yes.itertuples():
            nouns = RV.statement_nouns(str(r.statement), getattr(r, "llm_object", None))
            words = {RV.norm_noun(w) for w in cap.get(r.video_id, "").replace(",", " ").replace(".", " ").split()}
            rows.append(dict(video_id=r.video_id, material=str(r.llm_material), has_noun=bool(nouns),
                             in_caption=bool(nouns & words)))
        Cc = pd.DataFrame(rows)
        g = Cc[Cc.has_noun].groupby("material").in_caption.agg(["size", "mean"]).reset_index()
        out.table(out.csv(g, "data_caption_coverage"), "expert object named in the caption (all P sentences, by material)")
        # 16-frame uniform sampling (VideoMAE) vs expert times
        ser = get_series(c)
        rows = []
        for r, ti in zip(yes.itertuples(), tt):
            d = ser.get(r.video_id, {}).get("duration")
            if not d or not ti:
                continue
            samp = np.linspace(0, d, c.cfg["videomae"]["num_frames"])
            for a_, b_ in ti:
                inside = np.any((samp >= a_) & (samp <= b_))
                dist = 0.0 if inside else float(np.min(np.minimum(abs(samp - a_), abs(samp - b_))))
                rows.append(dict(video_id=r.video_id, duration=d, instant=a_ == b_, length=b_ - a_,
                                 frame_gap=d / (len(samp) - 1), sample_inside=inside, dist_to_sample=dist))
        T = pd.DataFrame(rows)
        if len(T):
            out.csv(T, "data_16frame_coverage")
            out.say(f"16-frame sampling: median frame gap {T.frame_gap.median():.2f}s; instantaneous expert times "
                    f"(n={int(T.instant.sum())}) with a sampled frame within 0.1s: "
                    f"{(T[T.instant].dist_to_sample <= 0.1).mean():.3f}, within 0.25s: "
                    f"{(T[T.instant].dist_to_sample <= 0.25).mean():.3f}; intervals (n={int((~T.instant).sum())}) "
                    f"containing a sampled frame: {T[~T.instant].sample_inside.mean():.3f}")


# ----------------------------------------------------------------------------------------------- 3 perception
def s_percep(out: Out, c: Ctx):
    ser = get_series(c)
    rows, reasons = [], []
    for r in c.V.itertuples():
        d = ser.get(r.video_id)
        if d is None:
            rows.append(dict(video_id=r.video_id, subset=r.subset, split=r.split, model=r.model, measured=False))
            continue
        st = d["stats"]
        objs = d["objs"]
        ex = [(k, x) for o in objs for k in [o] for x in o.disc if x.kind in ("vanish", "appear")]
        rows.append(dict(video_id=r.video_id, subset=r.subset, split=r.split, model=r.model, measured=True,
                         n_objs=len(objs), n_rigid=sum(o.material == "rigid" for o in objs),
                         n_liquid=sum(o.material in ("liquid", "liquid_surface") for o in objs),
                         track_success=st.get("track_success"), occlusion=st.get("occlusion_ratio"),
                         unknown_ratio=st.get("unknown_ratio"), bg_fail=st.get("bg_fail_ratio"),
                         id_switches=st.get("id_switches"), noun_coverage=st.get("caption_noun_coverage"),
                         rigid_reject=st.get("rigid_reject_ratio"),
                         exist_cand=len(ex), exist_verified=sum(x.verified for _, x in ex),
                         exist_verified_nontransient=sum(x.verified and not x.transient for _, x in ex)))
        for k, n in (st.get("exist_reasons") or {}).items():
            reasons.append(dict(subset=r.subset, split=r.split, reason=k, n=n))
    P = pd.DataFrame(rows)
    out.csv(P, "percep_per_video")
    out.say(f"measured (series present): {P.measured.mean():.3f} of {len(P)} train+val P/HN/CN videos")
    M = P[P.measured]
    cols = ["n_objs", "n_rigid", "n_liquid", "track_success", "occlusion", "unknown_ratio", "bg_fail", "id_switches",
            "noun_coverage", "exist_cand", "exist_verified", "exist_verified_nontransient"]
    cols = [x for x in cols if x in M and M[x].notna().any()]
    g = M.groupby("subset")[cols].mean().reset_index()
    out.table(out.csv(g, "percep_by_subset"), "perception statistics by subset (means)")
    zero = M.groupby("subset").apply(lambda d: pd.Series(dict(no_objects=(d.n_objs == 0).mean(),
                                                              no_rigid=(d.n_rigid == 0).mean(),
                                                              any_verified_exist=(d.exist_verified > 0).mean()))
                                     ).reset_index()
    out.table(out.csv(zero, "percep_coverage_by_subset"), "coverage by subset")
    V = M[M.split == "val"]
    a3 = [dict(signal=x, val_E3_auroc=auc((V.subset == "P").astype(int), V[x])) for x in cols]
    out.table(out.csv(pd.DataFrame(a3), "percep_signal_auroc_val"),
              "raw perception signals as scores (val, E3; >0.5 = higher in P) — label-correlated perception")
    if reasons:
        Rr = pd.DataFrame(reasons).groupby(["subset", "reason"]).n.sum().reset_index()
        Rr["share_in_subset"] = Rr.n / Rr.groupby("subset").n.transform("sum")
        out.table(out.csv(Rr.sort_values(["subset", "n"], ascending=[True, False]), "percep_exist_reasons"),
                  "existence candidates by outcome (ok = verified; others = held, reason)", n=60)


# ----------------------------------------------------------------------------------------------- 4 rules
def s_rules(out: Out, c: Ctx):
    T = rule_scores(c)
    T = T[T.split == "val"]
    rows = []
    for m, d in T.groupby("model"):
        d = d.merge(c.V[["video_id", "subset"]], on="video_id", suffixes=("_x", ""))
        for task in TASKS:
            dd, y = task_frame(d, task)
            s = dd.score.to_numpy(float)
            ev = np.isfinite(s)
            rows.append(dict(rule=m, task=task, n=len(dd), unknown_rate=1 - ev.mean(), auroc_unknown0=auc(y, u0(s)),
                             auroc_evaluable=auc(y[ev], s[ev]) if ev.sum() > 5 else np.nan,
                             auprc=ap(y, u0(s)), prevalence=y.mean()))
    out.table(out.csv(pd.DataFrame(rows), "rules_auroc_val"), "rules on val: AUROC (Unknown = 0) vs on evaluable only")
    ev = pickle.load(open(c.R / "rule_events.pkl", "rb"))
    from matter.engine.core import trusted
    D = c.V[c.V.split == "val"].set_index("video_id")
    rows = []
    for rule in [r for r in ("R-exist", "R-full", "R-mat") if r in ev["events"]]:
        tau = ev["chosen"][rule]["tau_c"]
        E = ev["events"][rule]
        hit = {}
        for v in D.index:
            for e in trusted(E.get(v, []), tau):
                hit.setdefault((e.pattern, e.material), set()).add(v)
        for (p, mat), vs in sorted(hit.items()):
            r = dict(rule=rule, pattern=p, material=mat)
            for sub in ("P", "HN", "CN"):
                ids = D.index[D.subset == sub]
                r[f"share_{sub}"] = len(vs & set(ids)) / max(len(ids), 1)
            lab = D.index[(D.subset == "P") & D.get("patterns_llm", pd.Series("", index=D.index)).fillna("")
                          .str.contains(p)]
            r["recall_on_P_with_pattern"] = len(vs & set(lab)) / max(len(lab), 1)
            r["n_P_with_pattern"] = len(lab)
            rows.append(r)
    out.table(out.csv(pd.DataFrame(rows), "rules_pattern_rates_val"),
              "trusted events by pattern x material (share of val videos per subset; recall on P labelled with it)",
              n=60)


# ----------------------------------------------------------------------------------------------- 5 features
def s_features(out: Out, c: Ctx):
    X = feats(c, "matter")
    X.columns = FEAT41
    D = c.V.set_index("video_id").loc[X.index]
    rows = []
    for col in FEAT41:
        x = X[col].to_numpy(float)
        r = dict(feature=col, mean=x.mean(), std=x.std(), min=x.min(), max=x.max(), zero=(x == 0).mean(),
                 minus1=(x == -1).mean(), nan=np.isnan(x).mean(), near_const=x.std() < 1e-6 or (x == x[0]).mean() > 0.99)
        for sp in ("train", "val"):
            m = (D.split == sp).to_numpy()
            dd = D[m]
            for task in ("E3 P vs HN+CN", "E2 P vs HN"):
                mm = dd.subset.isin(["P"] + TASKS[task][1]).to_numpy()
                r[f"auroc_{sp}_{task[:2]}"] = auc((dd.subset[mm] == "P").to_numpy(int), x[m][mm])
            r[f"mean_P_{sp}"] = x[m][(dd.subset == "P").to_numpy()].mean()
            r[f"mean_N_{sp}"] = x[m][(dd.subset != "P").to_numpy()].mean()
        rows.append(r)
    St = out.csv(pd.DataFrame(rows), "feat41_stats")
    St["auroc_dev_val"] = (St["auroc_val_E3"] - 0.5).abs()
    out.table(St.sort_values("auroc_dev_val", ascending=False)[
        ["feature", "zero", "minus1", "near_const", "auroc_train_E3", "auroc_val_E3", "auroc_val_E2"]],
        "41 features ranked by |val E3 AUROC − 0.5|")
    out.say(f"near-constant features: {int(St.near_const.sum())} / 41; features with |val AUROC−0.5| >= 0.05: "
            f"{int((St.auroc_dev_val >= 0.05).sum())}")
    corr = X.corr().abs().where(~np.eye(41, dtype=bool)).stack().sort_values(ascending=False)
    top = corr[corr > 0.9].reset_index().rename(columns={"level_0": "a", "level_1": "b", 0: "abs_r"})
    out.csv(top, "feat41_corr_over_0.9")
    out.say(f"feature pairs with |r| > 0.9: {len(top) // 2}")
    g = X.groupby(D.model.values).mean().T
    g["spread_across_generators"] = g.max(1) - g.min(1)
    out.csv(g.reset_index().rename(columns={"index": "feature"}), "feat41_by_generator")
    miss = (X[[f"maxZ_{p}" for p in PATTERNS]] == -1)
    rows = []
    for p in PATTERNS:
        mm = miss[f"maxZ_{p}"].to_numpy()
        vv = (D.split == "val").to_numpy()
        rows.append(dict(pattern=p, never_checkable=mm.mean(),
                         auroc_val_E3=auc(D.y[vv].to_numpy(), mm[vv].astype(float)),
                         cramers_v_generator=_cramers(mm, D.model.to_numpy())))
    out.table(out.csv(pd.DataFrame(rows), "feat41_missingness"),
              "missingness (pattern never checkable): share, as a score (val E3), association with generator")
    _classifiers(out, c, X, D)


def _cramers(a, b):
    t = pd.crosstab(a, b)
    if t.shape[0] < 2 or t.shape[1] < 2:
        return np.nan
    from scipy.stats import chi2_contingency
    chi2 = chi2_contingency(t, correction=False)[0]
    n = t.values.sum()
    return float(np.sqrt(chi2 / (n * (min(t.shape) - 1))))


def _classifiers(out, c, X, D):
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    tr, va = (D.split == "train").to_numpy(), (D.split == "val").to_numpy()
    y = D.y.to_numpy()
    sets = {"MATTER 41": X.to_numpy(float), "observability only (18)": X.iloc[:, OBS_IDX].to_numpy(float),
            "events only (29)": X.iloc[:, :29].to_numpy(float)}
    for key, name in (("raw_q_plus", "Raw-q+ 48"), ("qual", "quality 8")):
        try:
            Z = feats(c, key).loc[X.index].to_numpy(float)
            sets[name] = Z
        except Exception:
            pass
    models = {"logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000,
                                                                                      class_weight="balanced")),
              "MLP": lambda: make_pipeline(StandardScaler(), MLPClassifier((64,), alpha=1e-3, max_iter=500,
                                                                           early_stopping=True, random_state=0)),
              "grad. boosting": lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05,
                                                                       max_iter=200, random_state=0)}
    rows = []
    for sn, Z in sets.items():
        Z = np.nan_to_num(Z)
        for mn, mk in models.items():
            m = mk().fit(Z[tr], y[tr])
            p_tr, p_va = m.predict_proba(Z[tr])[:, 1], m.predict_proba(Z[va])[:, 1]
            e2 = va & D.subset.isin(["P", "HN"]).to_numpy()
            rows.append(dict(features=sn, classifier=mn, train_E3=auc(y[tr], p_tr), val_E3=auc(y[va], p_va),
                             val_E2=auc(y[e2], m.predict_proba(Z[e2])[:, 1]), val_AUPRC=ap(y[va], p_va)))
    T = rule_scores(c)
    for rname in ("R-exist", "R-full", "R-pvb"):
        d = T[(T.model == rname) & (T.split == "val")].set_index("video_id")
        if len(d):
            dd = D[va].join(d.score, how="left")
            rows.append(dict(features=f"{rname} rule score", classifier="none (Unknown = 0)", train_E3=np.nan,
                             val_E3=auc(dd.y, u0(dd.score)), val_E2=np.nan, val_AUPRC=ap(dd.y, u0(dd.score))))
    out.table(out.csv(pd.DataFrame(rows), "feat_classifiers"),
              "does the MATTER vector alone carry label information? (train -> val)")


# ----------------------------------------------------------------------------------------------- 6 shortcut
def s_shortcut(out: Out, c: Ctx):
    from sklearn.linear_model import LogisticRegression
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import OneHotEncoder
    D = c.V.copy()
    ser = get_series(c)
    D["duration"] = D.video_id.map(lambda v: ser.get(v, {}).get("duration", np.nan))
    tr, va = D[D.split == "train"], D[D.split == "val"]
    rows = []
    for name, cols in (("generator only", ["model"]), ("view only", ["view"]), ("generator + view", ["model", "view"])):
        enc = OneHotEncoder(handle_unknown="ignore").fit(tr[cols].astype(str))
        m = LogisticRegression(max_iter=2000).fit(enc.transform(tr[cols].astype(str)), tr.y)
        rows.append(dict(baseline=name, val_E3=auc(va.y, m.predict_proba(enc.transform(va[cols].astype(str)))[:, 1])))
    rows.append(dict(baseline="duration only", val_E3=auc(va.y, va.duration)))
    tf = TfidfVectorizer(min_df=3, ngram_range=(1, 2)).fit(tr.caption.fillna(""))
    m = LogisticRegression(max_iter=3000, C=1.0).fit(tf.transform(tr.caption.fillna("")), tr.y)
    rows.append(dict(baseline="caption only (TF-IDF + LR)", val_E3=auc(va.y, m.predict_proba(tf.transform(va.caption.fillna("")))[:, 1])))
    out.table(out.csv(pd.DataFrame(rows), "shortcut_baselines"),
              "non-visual shortcuts (val E3 AUROC; the baseline is 0.65–0.68)")
    try:
        S = fusion_scores(c)
        Dv = va.set_index("video_id").join(S, how="inner")
        T = rule_scores(c)
        ex = T[(T.model == "R-exist") & (T.split == "val")].set_index("video_id").score
        Dv["R-exist"] = u0(ex.reindex(Dv.index))
        rows = []
        for g, d in Dv.groupby("model"):
            r = dict(generator=g, n=len(d), P_share=d.y.mean())
            for mcol in ("M0", "M4", "R-exist"):
                if mcol in d:
                    r[f"auroc_{mcol}"] = auc(d.y, d[mcol])
            rows.append(r)
        out.table(out.csv(pd.DataFrame(rows), "shortcut_auroc_per_generator"), "val E3 AUROC within each generator")
        rows = []
        for mcol in ("M0", "M4", "R-exist"):
            if mcol not in Dv:
                continue
            ok = tot = 0
            for sc, d in Dv.groupby("scene"):
                p, n = d[d.y == 1][mcol].to_numpy(), d[d.y == 0][mcol].to_numpy()
                for a_ in p:
                    ok += (a_ > n).sum() + 0.5 * (a_ == n).sum()
                    tot += len(n)
            rows.append(dict(score=mcol, within_scene_pairs=tot, pair_accuracy=ok / tot if tot else np.nan))
        out.table(out.csv(pd.DataFrame(rows), "shortcut_within_scene"),
                  "within the same source scene (same caption): is the P video ranked above its non-P siblings?")
    except FileNotFoundError as e:
        out.say("no fusion scores:", e)


# ----------------------------------------------------------------------------------------------- 7 fusion
def _heads(n_aux, kind, cfgf):
    import torch
    import torch.nn as nn
    H, P_, dp = cfgf["hidden"], cfgf["rule_proj"], cfgf["dropout"]

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.ln = nn.LayerNorm(768)
            self.aux = nn.Sequential(nn.Linear(n_aux, P_), nn.GELU()) if n_aux else None
            if kind == "balanced":
                self.vproj = nn.Sequential(nn.Linear(768, P_), nn.GELU())
            din = {"video": 768, "matter": P_, "concat": 768 + P_, "balanced": 2 * P_, "residual": 768}[kind]
            self.head = nn.Sequential(nn.Linear(din, H), nn.GELU(), nn.Dropout(dp), nn.Linear(H, 1))
            if kind == "residual":
                self.ahead = nn.Sequential(nn.Linear(P_, 32), nn.GELU(), nn.Linear(32, 1))

        def parts(self, v, f):
            return self.ln(v), (self.aux(f) if self.aux is not None else None)

        def forward(self, v, f):
            zv, zf = self.parts(v, f)
            if kind == "video":
                z = zv
            elif kind == "matter":
                z = zf
            elif kind == "concat":
                z = torch.cat([zv, zf], -1)
            elif kind == "balanced":
                z = torch.cat([self.vproj(zv), zf], -1)
            else:
                return self.head(zv).squeeze(-1) + self.ahead(zf).squeeze(-1)
            return self.head(z).squeeze(-1)
    return M()


def _train(kind, Xv, Xf, y, tr, va, cfg, seed, fixed_epochs=None):
    import torch
    from matter.models.fusion import focal_loss
    c = cfg["fusion"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    Xf = None if Xf is None else Xf.astype(np.float32)
    if Xf is not None:
        mu, sd = Xf[tr].mean(0), Xf[tr].std(0) + 1e-6                      # train statistics only
        Xf = (Xf - mu) / sd
    n_aux = 0 if Xf is None else Xf.shape[1]
    model = _heads(n_aux, kind, c)
    T = lambda a: None if a is None else torch.tensor(a, dtype=torch.float32)
    v_t, f_t, y_t = T(Xv), T(Xf), T(y)
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    itr, iva = np.where(tr)[0], np.where(va)[0]
    best, state, bad, best_ep = -1, None, 0, 0
    epochs = fixed_epochs or c["epochs"]
    for ep in range(epochs):
        model.train()
        perm = itr[np.random.permutation(len(itr))]
        for i in range(0, len(perm), c["batch_size"]):
            b = torch.tensor(perm[i:i + c["batch_size"]])
            lg = model(v_t[b], None if f_t is None else f_t[b])
            loss = focal_loss(lg, y_t[b], c["focal_gamma"])
            opt.zero_grad()
            loss.backward()
            opt.step()
        if fixed_epochs:
            continue
        model.eval()
        with torch.no_grad():
            a_ = auc(y[iva], model(v_t[iva], None if f_t is None else f_t[iva]).numpy())
        if a_ > best:
            best, bad, best_ep = a_, 0, ep
            state = {k: x.detach().clone() for k, x in model.state_dict().items()}
        else:
            bad += 1
            if bad >= c["patience"]:
                break
    if state is not None:
        model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        s = model(v_t, f_t).numpy()
    return model, s, best_ep, (v_t, f_t)


def s_fusion(out: Out, c: Ctx):
    import torch
    seeds = c.cfg["fusion"]["seeds"][:1] if c.a.quick else c.cfg["fusion"]["seeds"]
    Fm = feats(c, "matter")
    D = c.V.set_index("video_id")
    vcf, vpl = vfeats(c, "_cf"), vfeats(c, "")
    ids = [i for i in D.index if i in Fm.index and i in vcf.index and i in vpl.index]
    D = D.loc[ids]
    y = D.y.to_numpy(float)
    tr, va = (D.split == "train").to_numpy(), (D.split == "val").to_numpy()
    Xf = Fm.loc[ids].to_numpy(np.float32)
    rng = np.random.default_rng(0)
    Xf_shuf = Xf.copy()
    for m in (tr, va):                                                     # break the row link, keep marginals
        w = np.where(m)[0]
        Xf_shuf[w] = Xf[rng.permutation(w)]
    out.say(f"videos: train {tr.sum()} (P {int(y[tr].sum())}), val {va.sum()} (P {int(y[va].sum())})")
    configs = [("video only", "video", "cf", None), ("MATTER only", "matter", "cf", Xf),
               ("concat (paper's ours)", "concat", "cf", Xf), ("concat, shuffled MATTER", "concat", "cf", Xf_shuf),
               ("dimension-balanced", "balanced", "cf", Xf), ("residual (video + MATTER logit)", "residual", "cf", Xf),
               ("video only, plain train features", "video", "plain", None),
               ("concat, plain train features", "concat", "plain", Xf)]
    rows, scores = [], {}
    for name, kind, ft, F_ in configs:
        Xv = np.where(tr[:, None], (vcf if ft == "cf" else vpl).loc[ids].to_numpy(np.float32),
                      vcf.loc[ids].to_numpy(np.float32))      # val rows always from the full model (identical in both)
        if kind == "matter":
            Xv = np.zeros_like(Xv)
        for seed in seeds:
            for mode, fe in (("early stop on val", None), ("fixed 20 epochs", 20)):
                model, s, ep, (v_t, f_t) = _train(kind, Xv, F_, y, tr, va, c.cfg, seed, fe)
                r = dict(model=name, features=ft, seed=seed, selection=mode, best_epoch=ep,
                         train_auroc=auc(y[tr], s[tr]), val_auroc=auc(y[va], s[va]))
                if mode == "early stop on val" and kind in ("concat", "balanced", "residual") and F_ is not None:
                    r.update(_attrib(model, v_t, f_t, y, va))
                rows.append(r)
                if mode == "early stop on val":
                    scores.setdefault(name, []).append(s)
    R = out.csv(pd.DataFrame(rows), "fusion_controlled")
    g = R.groupby(["model", "selection"])[["train_auroc", "val_auroc"]].agg(["mean", "std"]).round(3)
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    out.table(g.reset_index(), "controlled fusion (same head and optimiser; seeds)")
    att = R[R.filter(like="share_").notna().any(axis=1)] if R.filter(like="share_").shape[1] else R.iloc[0:0]
    if len(att):
        out.table(att.groupby("model")[[c_ for c_ in att.columns if c_.startswith(("share_", "norm_", "zero_"))]]
                  .mean().reset_index(), "branch use in the trained heads (val): grad×input share, norms, zeroing")
    S = pd.DataFrame({k: np.mean(v, 0) for k, v in scores.items()}, index=ids)
    S.loc[D.index[va]].to_csv(out.d / "fusion_controlled_val_scores.csv")
    # late fusion of the two single-branch heads (no fitting: z-scored mean), on val
    if {"video only", "MATTER only"} <= set(S):
        zs = lambda x: (x - x[tr].mean()) / (x[tr].std() + 1e-9)
        late = zs(S["video only"].to_numpy()) + zs(S["MATTER only"].to_numpy())
        out.say(f"score-level late fusion (z-mean of video-only and MATTER-only heads): val E3 {auc(y[va], late[va]):.3f}"
                f" vs video only {auc(y[va], S['video only'].to_numpy()[va]):.3f}")
    # distribution shift: train(cf) rows vs val rows of the VideoMAE feature, and fold alignment
    _shift(out, c, D, vcf, vpl, ids, tr, va)


def _attrib(model, v_t, f_t, y, va):
    import torch
    iv = torch.tensor(np.where(va)[0])
    v = v_t[iv].clone().requires_grad_(True)
    f = f_t[iv].clone().requires_grad_(True)
    s = model(v, f)
    s.sum().backward()
    gv = (v.grad * v).abs().sum(1).mean().item()
    gf = (f.grad * f).abs().sum(1).mean().item()
    with torch.no_grad():
        zv, zf = model.parts(v_t[iv], f_t[iv])
        base = model(v_t[iv], f_t[iv]).numpy()
        no_f = model(v_t[iv], torch.zeros_like(f_t[iv])).numpy()                 # MATTER at its train mean
        no_v = model(v_t[iv] * 0 + v_t[iv].mean(0, keepdim=True), f_t[iv]).numpy()
    yv = y[va]
    return dict(share_matter_gradxinput=gf / (gv + gf + 1e-12), norm_video_branch=zv.norm(dim=1).mean().item(),
                norm_matter_branch=zf.norm(dim=1).mean().item(), zero_matter_val_auroc=auc(yv, no_f),
                zero_video_val_auroc=auc(yv, no_v), full_val_auroc=auc(yv, base))


def _shift(out, c, D, vcf, vpl, ids, tr, va):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    from _common import vmae_labeled
    from matter.data.splits import crossfit_folds
    rows = []
    for name, V_ in (("cross-fitted train vs val", vcf), ("plain train vs val", vpl)):
        X = V_.loc[ids].to_numpy(np.float32)
        m = tr | va
        lab = tr[m].astype(int)
        sc = cross_val_score(LogisticRegression(max_iter=2000, C=0.1), X[m], lab, cv=5, scoring="roc_auc")
        rows.append(dict(check=name, domain_classifier_auroc=float(sc.mean()),
                         mean_norm_train=float(np.linalg.norm(X[tr], axis=1).mean()),
                         mean_norm_val=float(np.linalg.norm(X[va], axis=1).mean())))
    lab = vmae_labeled(c.cfg, "e3")
    trl = lab[lab.split == "train"]
    fold = crossfit_folds(trl, 5, c.cfg["data"]["seed"])
    fold_of = dict(zip(trl.video_id, fold))
    leak = trl.assign(f=fold.values).groupby("scene").f.nunique().gt(1).sum()
    ftr = [i for i in np.array(ids)[tr] if i in fold_of]
    X = vcf.loc[ftr].to_numpy(np.float32)
    fl = np.array([fold_of[i] for i in ftr])
    acc = cross_val_score(LogisticRegression(max_iter=3000, C=0.1), X, fl, cv=5, scoring="accuracy").mean()
    rows.append(dict(check="cross-fit folds: scenes split across folds", domain_classifier_auroc=np.nan,
                     value=int(leak)))
    rows.append(dict(check="cross-fit folds: fold id predictable from the feature (accuracy; chance 0.2)",
                     domain_classifier_auroc=np.nan, value=float(acc)))
    out.table(out.csv(pd.DataFrame(rows), "fusion_shift"),
              "feature shift (0.5 = train and val rows indistinguishable) and fold alignment")


# ----------------------------------------------------------------------------------------------- 8 complementarity
def s_complement(out: Out, c: Ctx):
    S = fusion_scores(c)
    T = rule_scores(c)
    D = c.V[c.V.split == "val"].set_index("video_id")
    ev = pickle.load(open(c.R / "rule_events.pkl", "rb"))
    rule = "R-exist" if "R-exist" in set(T.model) else "R-full"
    r = T[(T.model == rule) & (T.split == "val")].set_index("video_id").score
    D = D.join(S[[m for m in ("M0", "M4", "M4-late") if m in S]], how="inner")
    D["MATTER"] = u0(r.reindex(D.index))
    y = D.y.to_numpy()
    neg = y == 0
    tau = ev["chosen"].get(rule, {}).get("tau_video", np.nan)
    flag_m = (D.MATTER.to_numpy() >= tau) & (D.MATTER.to_numpy() > 0) if np.isfinite(tau) else D.MATTER.to_numpy() > 0
    fpr = flag_m[neg].mean()
    out.say(f"rule {rule}: tau_video {tau:.3f}; val false-alarm rate on HN+CN {fpr:.3f}; recall on P {flag_m[~neg].mean():.3f}")
    flags = {"MATTER": flag_m}
    for m in ("M0", "M4", "M4-late"):
        if m in D:
            flags[m] = D[m].to_numpy() >= thr_at_fpr(D[m].to_numpy()[neg], fpr)
    for m, f in flags.items():
        out.say(f"  {m}: recall {f[~neg].mean():.3f}, false alarms {f[neg].mean():.3f}")
    a, b = flags["M0"], flags["MATTER"]
    correct_a, correct_b = np.where(y == 1, a, ~a), np.where(y == 1, b, ~b)
    grp = np.select([correct_a & correct_b, correct_a & ~correct_b, ~correct_a & correct_b],
                    ["both correct", "baseline only", "MATTER only"], "both wrong")
    D["group"] = grp
    D["cls"] = np.where(y == 1, "P", D.subset)
    ser = get_series(c)
    D["duration"] = [ser.get(v, {}).get("duration", np.nan) for v in D.index]
    D["unknown_ratio"] = [ser.get(v, {}).get("stats", {}).get("unknown_ratio", np.nan) for v in D.index]
    D["n_rigid"] = [sum(o.material == "rigid" for o in ser.get(v, {}).get("objs", [])) for v in D.index]
    from matter.eval import rave as RV
    D["RAVE"] = RV.rave_mask(D.reset_index()) & (y == 1)
    tab = D.groupby(["cls", "group"]).size().unstack(fill_value=0)
    out.table(out.csv(tab.reset_index(), "complement_groups"), f"val groups at the rule's false-alarm rate ({fpr:.3f})")
    prof = D.groupby(["cls", "group"]).agg(n=("y", "size"), RAVE=("RAVE", "mean"), duration=("duration", "mean"),
                                           unknown_ratio=("unknown_ratio", "mean"), n_rigid=("n_rigid", "mean")).reset_index()
    out.csv(prof, "complement_group_profiles")
    gen = D.groupby(["cls", "group", "model"]).size().reset_index(name="n")
    out.csv(gen, "complement_group_generators")
    if "M4" in flags:
        f4 = flags["M4"]
        c4 = np.where(y == 1, f4, ~f4)
        mo = grp == "MATTER only"
        bo = grp == "baseline only"
        out.say(f"ours (M4) at the same false-alarm rate: recovers {c4[mo].mean() if mo.any() else np.nan:.3f} of "
                f"MATTER-only-correct videos (n={mo.sum()}), keeps {c4[bo].mean() if bo.any() else np.nan:.3f} of "
                f"baseline-only-correct (n={bo.sum()}); baseline wrong -> ours right: "
                f"{np.mean(c4[~correct_a]) if (~correct_a).any() else np.nan:.3f}; "
                f"baseline right -> ours wrong: {np.mean(~c4[correct_a]):.3f}")
    from scipy.stats import spearmanr
    out.say(f"rank correlation baseline vs MATTER: P videos {spearmanr(D.M0[y == 1], D.MATTER[y == 1]).correlation:.3f}, "
            f"negatives {spearmanr(D.M0[neg], D.MATTER[neg]).correlation:.3f}")
    out.say(f"either-correct oracle (not achievable; shows overlap only): "
            f"{np.mean(correct_a | correct_b):.3f} vs baseline {correct_a.mean():.3f}, MATTER {correct_b.mean():.3f}")
    D.reset_index().to_csv(out.d / "complement_val_videos.csv", index=False)


# ----------------------------------------------------------------------------------------------- 9 stats
def s_stats(out: Out, c: Ctx):
    nb = 200 if c.a.quick else 2000
    S = fusion_scores(c)
    T = rule_scores(c)
    D = c.V[c.V.split == "val"].set_index("video_id").join(S, how="inner")
    for rn in ("R-exist", "R-full"):
        r = T[(T.model == rn) & (T.split == "val")].set_index("video_id").score
        if len(r):
            D[rn] = u0(r.reindex(D.index))
    from matter.eval import rave as RV
    rv = RV.rave_mask(D.reset_index())
    rows = []
    pairs = [("M4", "M0"), ("M4-late", "M0"), ("R-exist", "M0"), ("M4", "M4-late")]
    for task in TASKS:
        for sub in ("all", "RAVE positives"):
            d, y = task_frame(D.reset_index(), task)
            if sub == "RAVE positives":
                keep = (y == 0) | rv[D.reset_index().subset.isin(["P"] + TASKS[task][1]).to_numpy()]
                d, y = d[keep], y[keep]
            for a_, b_ in pairs:
                if a_ not in d or b_ not in d:
                    continue
                for mname, mf in (("AUROC", auc), ("AUPRC", ap)):
                    d0, lo, hi, pg = scene_paired_boot(y, d[a_].to_numpy(), d[b_].to_numpy(), d.scene.to_numpy(), mf, nb)
                    rows.append(dict(task=task, positives=sub, metric=mname, a=a_, b=b_, a_value=mf(y, d[a_]),
                                     b_value=mf(y, d[b_]), diff=d0, lo=lo, hi=hi, p_boot_gt0=pg, n=len(d),
                                     scenes=d.scene.nunique()))
    out.table(out.csv(pd.DataFrame(rows), "stats_paired_bootstrap"), "scene-paired bootstrap (val)", n=60)
    F = pd.read_pickle(c.R / "fusion_scores_e3_cf.pkl")
    F = F[(F.split == "val") & F.video_id.isin(c.ids)]
    yv = dict(zip(c.V.video_id, c.V.y))
    sd = F.groupby(["model", "seed"]).apply(lambda d: auc([yv[v] for v in d.video_id], d.score)).rename("auroc").reset_index()
    out.table(out.csv(sd.groupby("model").auroc.agg(["mean", "std", "min", "max"]).reset_index(), "stats_seed_spread"),
              "per-seed val E3 AUROC")
    d, y = task_frame(D.reset_index(), "E3 P vs HN+CN")
    rows = []
    from sklearn.metrics import balanced_accuracy_score, precision_score, recall_score, f1_score
    for m in [x for x in ("M0", "M4", "M4-late", "R-exist") if x in d]:
        s = d[m].to_numpy()
        thr = thr_at_fpr(s[y == 0], 0.10)
        p = s >= thr
        rows.append(dict(model=m, threshold_rule="FPR 10% on val negatives (chosen on val: optimistic)",
                         balanced_acc=balanced_accuracy_score(y, p), precision=precision_score(y, p, zero_division=0),
                         recall=recall_score(y, p), f1=f1_score(y, p), mean_score_P=s[y == 1].mean(),
                         mean_score_N=s[y == 0].mean()))
    out.table(out.csv(pd.DataFrame(rows), "stats_threshold_metrics"), "threshold metrics (E3 val) and score direction")
    # protocol checks
    Vall = videos(c.cfg)
    leaks = int(Vall.groupby("scene").split.nunique().gt(1).sum())
    z = np.load(c.F / "rule_features.npz", allow_pickle=True)
    rows = [dict(check="scenes in more than one split (all splits, counts only)", value=leaks),
            dict(check="train/val P/HN/CN videos without a MATTER vector", value=int(len(c.ids - set(z["ids"])))),
            dict(check="duplicate ids in rule_features", value=int(len(z["ids"]) - len(set(z["ids"])))),
            dict(check="val positives / negatives", value=f"{int(D.y.sum())} / {int((D.y == 0).sum())}"),
            dict(check="train positives / negatives", value=f"{int(c.V[c.V.split == 'train'].y.sum())} / "
                                                            f"{int((c.V[c.V.split == 'train'].y == 0).sum())}")]
    out.table(out.csv(pd.DataFrame(rows), "stats_protocol"), "protocol checks")


# ----------------------------------------------------------------------------------------------- main
def main():
    p = parser(__doc__)
    p.add_argument("--quick", action="store_true", help="1 seed, 200 bootstrap resamples")
    p.add_argument("--only", default="", help="comma list of sections: data,percep,rules,features,shortcut,fusion,"
                                              "complement,stats")
    a, cfg = setup(p)
    c = load(cfg, a)
    out = Out(wd(cfg, "results") / "rca_1211")
    out.say(f"# MATTER root-cause audit — train/val only (work: {cfg['paths']['work']})\n")
    out.say(f"evaluated videos: train {int((c.V.split == 'train').sum())}, val {int((c.V.split == 'val').sum())}; "
            f"test rows are never loaded or used")
    secs = [("data (2)", s_data), ("percep (3)", s_percep), ("rules (4)", s_rules), ("features (5)", s_features),
            ("shortcut (6)", s_shortcut), ("fusion (7)", s_fusion), ("complement (8)", s_complement),
            ("stats (9)", s_stats)]
    only = {x.strip() for x in a.only.split(",") if x.strip()}
    for name, fn in secs:
        if not only or name.split()[0] in only:
            section(out, name, fn, c)
            out.write()
    out.write()
    print(f"\n-> {out.d}/summary.md and the CSVs next to it")


if __name__ == "__main__":
    main()
