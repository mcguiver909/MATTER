"""Pilot steps 5-6: minimal model comparison and context validity on the dev candidate table (scene 5-fold).

  python scripts/64_pilot_models.py $S [--split dev] [--folds 5] [--seeds 0] [--boot 300] [--fast]

Inputs : <work>/pilot/candidates_<split>.pkl, steps_<split>.npz (from 62)
Outputs: <work>/pilot/results/
           models.csv          per fold x seed x model: candidate + event metrics (fold-val), train/val NLL
           ablation.csv        group removal, context shuffle (controlled), rules+learned gate
           features.csv        single-feature AUROC (violation vs CN-normal; vs each cause), missing rate, means
           bootstrap.csv       scene-bootstrap CI (dev-wide OOF scores) for key metrics per model
           oof_scores.pkl      out-of-fold score per candidate per model (for 63/65 and tau calibration)
         <work>/pilot/training_logs/<model>/fold_k/seed_s/{config.json,metrics.csv,summary.json,best_checkpoint.joblib}
         <work>/pilot/results/roundtrip.json
All on train+val. Test is never read (62 refuses it).
"""
from __future__ import annotations
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from _common import parser, setup, videos, git_commit, EVAL_SUBSETS  # noqa: E402
from matter.config import work_dir  # noqa: E402
from matter.context import (FEATURES, GROUPS, MISSING_BITS, gt_all_patterns, ORACLE_FEATURES, ORACLE_GROUPS,  # noqa: E402
                            ORACLE_MISSING_BITS, VIS_FEATURES)  # noqa: E402
from matter.eval.rave import load_synonyms  # noqa: E402
from matter.pilot import (PilotModel, HISTORY, rule_v1b, auroc, ap, brier_ece, tau_fp_per_video, candidate_metrics,  # noqa: E402
                          event_metrics, scene_bootstrap, shuffle_groups, write_log, _sigmoid, SOURCE,
                          evidence_reliability, selective_metrics, ORACLE_STRATA, stratum_mask, FEATURE_SETS, DINO_FEATURES, tau_inner_oof,
                          paired_scene_bootstrap, oracle_metrics, cn_normal, ORACLE_FEATURE_SETS)

# M0 rule_v1b | M1 history_only | M2 videomae_window (needs results/m0_sw_dev.csv from 45 --all) | M3 supervised / mlp
# on the context vector | M4 supervised_plus_vm (context + VideoMAE window logit). Density models kept as comparison.
MODELS = ["rule_v1b", "history_only", "v2_cvp", "diag_gauss", "shrink_gauss", "gmm", "supervised", "mlp",
          "supervised_history",      # audit I-21: same logistic head, visibility/history features only
          "supervised_cnp",          # audit I-07: supervised with weak normal(P/HN) rows as extra negatives
          "missing_only", "type_len_only", "videomae_window", "supervised_plus_vm"]
REAL = {"videomae_window": "supervised", "supervised_plus_vm": "supervised", "supervised_history": "supervised",
        "supervised_cnp": "supervised"}
NORMAL_SET = {"supervised_cnp": "cn+p"}
# paired scene-bootstrap contrasts (audit I-15): (a, b) -> CI of metric(a) - metric(b)
PAIRS = [("supervised", "rule_v1b"), ("supervised", "type_len_only"), ("supervised", "missing_only"),
         ("supervised", "supervised_history"), ("supervised", "shrink_gauss"), ("mlp", "supervised"),
         ("supervised_cnp", "supervised")]


# --table oracle (70): its own feature schema (no transition-dependent columns), no rule / step / kind models (kind is
# derived from the expert statement there and must not be an input), no event-level detection metrics
LABEL_RULE = "match_gt_v2_one_rep"
ORACLE_MODELS = ["history_only", "diag_gauss", "shrink_gauss", "gmm", "supervised", "mlp", "supervised_vis",
                 "supervised_history", "missing_only", "type_len_only"]
ORACLE_PAIRS = [("supervised", "supervised_vis"), ("supervised", "supervised_history"), ("supervised", "missing_only"),
                ("supervised", "type_len_only"), ("supervised", "shrink_gauss"), ("mlp", "supervised"), ("mlp", "supervised_vis")]
# type_len_only on the oracle tables is a nuisance baseline, not a context model: it may see the direction (label information)
# so that it bounds what the event type and the run / gap lengths alone can explain
ORACLE_TYPE_LEN = ["is_vanish", "run_len_ref_s", "gap_len_ref_s"]
STRATUM_METRICS = ["auroc_T", "ap_T", "auroc_N", "ap_N", "auroc_Neasy", "ap_Neasy", "auroc_viol_vs_p_weak"]
LABEL_COLS = ["gt_idx", "gt_t0", "gt_t1", "direction", "gt_n_tracks", "ambiguous", "neg_type",
              "transition_within_0_5s", "transition_offset_s", "ref_offset_s", "duration_s", "noun_key", "is_vanish", "run_len_ref_s", "gap_len_ref_s", "end_censored", "ref_missing", "cause", "label"]      # never model inputs
CTX = dict(table="candidates", feats=FEATURES, groups=GROUPS, bits=MISSING_BITS, history=HISTORY, sets=FEATURE_SETS)


def use_table(table):
    if table.startswith("oracle"):
        CTX.update(table=table, feats=ORACLE_FEATURES, groups=ORACLE_GROUPS, bits=ORACLE_MISSING_BITS,
                   history=[f for f in HISTORY if f in ORACLE_FEATURES], sets=ORACLE_FEATURE_SETS)
        REAL["supervised_vis"] = "supervised"
        assert not set(LABEL_COLS) & set(ORACLE_FEATURES + DINO_FEATURES), "label information among the model inputs"


def feats_for(name):
    if name == "supervised_vis":
        return VIS_FEATURES
    if name == "videomae_window":
        return ["vm_logit", "vm_missing"]
    if name == "supervised_plus_vm":
        return CTX["feats"] + ["vm_logit", "vm_missing"]
    if name in ("history_only", "supervised_history"):
        return CTX["history"]
    if name == "missing_only":
        return CTX["bits"]
    if name == "type_len_only":
        return ORACLE_TYPE_LEN if CTX["table"].startswith("oracle") else ["is_D", "is_A", "is_R", "run_len_pre", "gap_len"]
    return CTX["feats"]


def scene_folds(df, k, seed=0):
    """df = the table of ALL evaluated videos: folds built from candidate rows only would leave scenes without
    candidates out of every validation fold (FP/video and event-recall denominators, I-11 / I-12)."""
    rng = np.random.default_rng(seed)
    scenes = np.array(sorted(df.scene.unique()))
    rng.shuffle(scenes)
    return [set(s) for s in np.array_split(scenes, k)]


def gts_from(cfg, video_ids):
    """Expert V1/V2 events for ALL given videos (also those without candidates; audit I-12)."""
    S = pd.read_pickle(Path(cfg["paths"]["work"]) / "statements_llm.pkl")
    return gt_all_patterns(S, video_ids)


def make_model(name, seed):
    return PilotModel(REAL.get(name, name), feats_for(name), seed=seed, normal_set=NORMAL_SET.get(name, "cn"))


def fit_score(name, tr, va, steps_tr, seed, log_dir):
    feats = feats_for(name)
    real = REAL.get(name, name)
    m = make_model(name, seed)
    m.name_out = name
    labels = tr.label.values
    m.fit(tr, labels, steps_tr)
    s_tr, s_va = m.score(tr, steps_tr), m.score(va, None)
    # common evaluation loss: for density models NLL on CN normals (train / val); for logistic BCE
    summ = dict(n_train=len(tr), n_val=len(va),
                n_viol_train=int((tr.label == "violation").sum()), n_viol_val=int((va.label == "violation").sum()),
                n_scenes_val=int(va.scene.nunique()), **{f"info_{k}": v for k, v in m.info.items()})
    if real in ("diag_gauss", "shrink_gauss", "gmm", "history_only"):
        for split, d in (("train", tr), ("val", va)):
            nm = d[cn_normal(d)]
            if not len(nm):
                continue
            raw = m.score(nm, None, calibrated=False)
            summ[f"nll_normal_{split}"] = float(np.mean(raw))
            for ty in ("D", "A", "R"):
                mm = nm.kind.values == ty
                summ[f"nll_{ty}_{split}"] = float(np.mean(raw[mm])) if mm.any() else np.nan
                summ[f"n_{ty}_{split}"] = int(mm.sum())
    elif real not in ("rule_v1b",):
        for split, d, s in (("train", tr, s_tr), ("val", va, s_va)):
            keep = np.isin(d.label.values, ["violation", "normal"])
            y = (d.label.values[keep] == "violation").astype(float)
            p = _sigmoid(s[keep]) if real != "v2_cvp" else None
            if p is not None and len(np.unique(y)) == 2:
                summ[f"bce_{split}"] = float(-np.mean(y * np.log(p + 1e-9) + (1 - y) * np.log(1 - p + 1e-9)))
                b, e = brier_ece(y, p)
                summ[f"brier_{split}"], summ[f"ece_{split}"] = b, e
                summ[f"auroc_{split}"] = auroc(y, s[keep]); summ[f"ap_{split}"] = ap(y, s[keep])
    write_log(log_dir, dict(model=name, features=feats, seed=seed), m.log, summ)
    return m, s_va, summ


def main():
    p = parser("pilot models")
    p.add_argument("--split", default="dev")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seeds", default="0")
    p.add_argument("--boot", type=int, default=300)
    p.add_argument("--jobs", type=int, default=8, help="processes for the bootstrap")
    p.add_argument("--fast", action="store_true", help="skip gmm and bootstrap")
    p.add_argument("--table", default="candidates", help="candidates (auto D/A/R, 62) | oracle (GT-time-conditioned, 70)")
    p.add_argument("--allow-vm-leak", action="store_true", help="report M2/M4 although the e3 VideoMAE logits are in-sample on dev (audit I-02)")
    a, cfg = setup(p)
    use_table(a.table)
    ORC = a.table.startswith("oracle")          # oracle | oracle_matched (70 --matched)
    commit = git_commit()
    pd_ = work_dir(cfg, "pilot")
    df = pd.read_pickle(pd_ / f"{a.table}_{a.split}.pkl")
    if ORC:
        print(f"rows without a usable reference frame, dropped: {df.ref_missing.eq(1).groupby(df.label).sum().to_dict()}")
        df = df[df.ref_missing == 0].reset_index(drop=True)
        df["is_vanish"] = (df.direction == "vanish").astype(float)
        df["kind"] = "O"                            # one type for the per-type density models: direction is label information
    assert not (df.split == "test").any()
    # every dev video (also those without candidates): denominators for FP/video and event recall (I-11, I-12)
    V = videos(cfg)
    V = V[V.split.isin(["train", "val"] if a.split == "dev" else [a.split]) & V.subset.isin(EVAL_SUBSETS)]
    assert not (V.split == "test").any()
    st = np.load(pd_ / f"steps_{a.split}.npz", allow_pickle=True)
    V = V[V.video_id.isin(set(st["video_ids"]))]        # the videos 62 was run on (a --limit table has --limit denominators)
    out_root = work_dir(cfg, "pilot") if a.table == "candidates" else work_dir(cfg, "pilot", a.table)   # separate per table
    for ty in ("D", "A", "R"):
        df[f"is_{ty}"] = (df.kind == ty).astype(float)
    steps_all, vid_order = st["steps"], st["video_ids"]
    vid_of_step = vid_order[steps_all[:, 0].astype(int)] if len(steps_all) else np.array([])
    vid_index = {v: i for i, v in enumerate(vid_order)}
    df["vid_idx"] = df.video_id.map(vid_index).fillna(-1).astype(int)
    gts = gts_from(cfg, V.video_id.unique())
    SYN = load_synonyms(Path("configs/rave_synonyms.yaml")) if Path("configs/rave_synonyms.yaml").exists() else {}
    res_dir = out_root / "results"; res_dir.mkdir(parents=True, exist_ok=True)
    models = [m for m in (ORACLE_MODELS if ORC else MODELS) if not (a.fast and m == "gmm")]
    groups, feats_all = CTX["groups"], CTX["feats"]
    # optional M2/M4 feature: VideoMAE E3 logit of the 1 s window nearest to the candidate time (45 --all)
    vm = work_dir(cfg, "results") / f"m0_sw_{a.split}.csv"
    df["vm_logit"], df["vm_missing"] = 0.0, 1.0
    if vm.exists():
        W = pd.read_csv(vm); W = W[W.length == 1.0]
        by = {v: g for v, g in W.groupby("video_id")}
        for i, c in enumerate(df.itertuples()):
            g = by.get(c.video_id)
            if g is not None and len(g):
                j = int(np.argmin(np.abs((g.t0.values + g.t1.values) / 2 - c.t)))
                df.iat[i, df.columns.get_loc("vm_logit")] = float(g.logit.values[j]); df.iat[i, df.columns.get_loc("vm_missing")] = 0.0
        print(f"VideoMAE window logits attached for {int((df.vm_missing == 0).sum())}/{len(df)} candidates")
    if not ORC and (not vm.exists() or not a.allow_vm_leak):
        print("M2 (videomae_window) and M4 (supervised_plus_vm) NOT RUN (N/A): "
              + ("no results/m0_sw_<split>.csv" if not vm.exists() else "e3 logits are in-sample on dev (audit I-02); pass --allow-vm-leak to report them as leaked"))
        models = [m for m in models if m not in ("videomae_window", "supervised_plus_vm")]
    dino_f = pd_ / f"{a.table}_{a.split}_dino.pkl"
    n_before = len(df)
    if dino_f.exists():
        dk = ["row_id"] if ORC else ["video_id", "track", "kind", "t"]
        df = df.merge(pd.read_pickle(dino_f)[dk + DINO_FEATURES], on=dk, how="left")
        assert len(df) == n_before, "DINO table keys are not unique"
        df[DINO_FEATURES] = df[DINO_FEATURES].fillna({f: (1.0 if f == "dino_missing" else 0.0) for f in DINO_FEATURES})
        print(f"DINO features attached ({int((df.dino_missing == 0).sum())}/{len(df)} candidates)")
    else:
        df["dino_missing"] = 1.0
        for f in DINO_FEATURES:
            if f not in df:
                df[f] = 0.0
    sets_avail = {k: v for k, v in CTX["sets"].items() if "dino" not in k or dino_f.exists()}
    rel = evidence_reliability(df)
    import time as _time, resource
    _t0 = _time.time()
    folds = scene_folds(V, a.folds)
    assert df.scene.isin(set(V.scene)).all()
    ev = (lambda *x, **k: {}) if ORC else event_metrics     # no event-level detection on the GT-time-conditioned table
    fold_of = np.full(len(df), -1)

    def metrics(d, s_, tau_):
        return {**candidate_metrics(d, s_, tau_), **(oracle_metrics(d, s_) if ORC else {})}
    seeds = [int(s) for s in a.seeds.split(",")]
    rows, abl_rows = [], []
    oof = {m: np.full(len(df), np.nan) for m in models}
    oof_abl: dict = {}
    mem_scores = {}                                   # fold-0 in-memory val scores for the roundtrip check (I-13)
    log_root = out_root / "training_logs"
    for k, val_scenes in enumerate(folds):
        va_m = df.scene.isin(val_scenes).values
        fold_of[va_m] = k
        tr, va = df[~va_m].reset_index(drop=True), df[va_m].reset_index(drop=True)
        steps_tr = steps_all[~np.isin(vid_of_step, va.video_id.unique())] if len(steps_all) else None
        cn_tr = tr[(tr.subset == "CN")]
        V_tr, V_va = V[~V.scene.isin(val_scenes)], V[V.scene.isin(val_scenes)]
        n_cn_tr = int((V_tr.subset == "CN").sum())
        n_vid_va = {s_: int((V_va.subset == s_).sum()) for s_ in ("CN", "HN")}
        gts_va = {v: g for v, g in gts.items() if v in set(V_va.video_id)}
        for seed in seeds:
            for name in models:
                log_dir = log_root / name / f"fold_{k}" / f"seed_{seed}"
                log_dir.mkdir(parents=True, exist_ok=True)
                m, s_va, summ = fit_score(name, tr, va, steps_tr, seed, log_dir)
                s_cn_tr = m.score(cn_tr, steps_tr if name == "v2_cvp" else None)
                if name == "v2_cvp":                      # val scores need the val steps
                    steps_va = steps_all[np.isin(vid_of_step, va.video_id.unique())]
                    s_va = m.score(va, steps_va)
                    if seed == seeds[0]:
                        oof[name][va_m] = s_va
                if k == 0 and seed == seeds[0]:
                    mem_scores[name] = s_va.copy()
                # tau (I-08): inner scene-OOF CN scores of the fold-train set; rule/v2 keep the in-sample tau
                if name in ("rule_v1b", "v2_cvp"):
                    tau, tau_method = tau_fp_per_video(s_cn_tr, cn_tr.video_id.values, 0.1, n_videos=n_cn_tr), "train_in_sample"
                else:
                    tau = tau_inner_oof(lambda d, _n=name, _s=seed: make_model(_n, _s).fit(d, d.label.values), tr, 0.1, k=3,
                                        seed=seed, n_cn_videos=n_cn_tr)
                    tau_method = "inner_oof"
                    if not np.isfinite(tau):
                        tau, tau_method = tau_fp_per_video(s_cn_tr, cn_tr.video_id.values, 0.1, n_videos=n_cn_tr), "train_in_sample_fallback"
                summ["tau_method"] = tau_method
                tr_sc = sorted(tr.scene.unique())
                m.save(log_dir / "best_checkpoint.joblib", extra=dict(      # I-24
                    model=name, table=a.table, fold=k, git_commit=commit, label_rule=LABEL_RULE, tau=float(tau), tau_method=tau_method,
                    train_scenes_sha1=hashlib.sha1("\n".join(map(str, tr_sc)).encode()).hexdigest(), n_train_scenes=len(tr_sc),
                    train_videos=sorted(tr.video_id.unique())))
                cm = candidate_metrics(va, s_va, tau)
                cm.update(selective_metrics(va, s_va, rel[va_m], tau))
                # reliability validity: does r predict whether the decision at tau is correct? (labelled CN/viol only)
                lab = va.label.values
                lm = (lab == "violation") | cn_normal(va)
                if ORC:
                    cm.update(oracle_metrics(va, s_va))
                correct = ((s_va > tau).astype(int) == (lab == "violation").astype(int))[lm]
                cm["rel_auroc_correct"] = auroc(correct.astype(int), rel[va_m][lm]) if len(np.unique(correct)) == 2 else np.nan
                em = ev(va, s_va, tau, gts_va, None, syn=SYN, n_videos=n_vid_va)
                rows.append(dict(fold=k, seed=seed, model=name, tau=tau, **summ, **cm, **em))
                if seed == seeds[0]:
                    oof[name][va_m] = s_va
                # --- 4-way feature-set comparison (same candidates / folds / head): base35, +raft, +dino, +both
                if name in ("supervised", "mlp", "shrink_gauss") and seed == seeds[0]:
                    for fs_name, fs in sets_avail.items():
                        m7 = PilotModel(name, fs, seed=seed).fit(tr, tr.label.values)
                        s7 = m7.score(va)
                        oof_abl.setdefault((name, f"set_{fs_name}"), np.full(len(df), np.nan))[va_m] = s7
                        tau7 = tau_fp_per_video(m7.score(cn_tr), cn_tr.video_id.values, 0.1, n_videos=n_cn_tr)   # ablations: in-sample tau (cost), flagged
                        abl_rows.append(dict(fold=k, model=name, ablation=f"set_{fs_name}", tau_method="train_in_sample", **metrics(va, s7, tau7),
                                             **ev(va, s7, tau7, gts_va, None, syn=SYN, n_videos=n_vid_va)))
                # --- ablations on the two main learned models
                if name in ("shrink_gauss", "supervised", "mlp") and seed == seeds[0]:
                    for src, fs in SOURCE.items():
                        feats = [f for f in feats_all if f not in fs]
                        if len(feats) == len(feats_all):          # source absent from the base vector (e.g. dino)
                            continue
                        m6 = PilotModel(name, feats, seed=seed).fit(tr, tr.label.values)
                        s6 = m6.score(va)
                        tau6 = tau_fp_per_video(m6.score(cn_tr), cn_tr.video_id.values, 0.1, n_videos=n_cn_tr)
                        abl_rows.append(dict(fold=k, model=name, ablation=f"minus_src_{src}", **metrics(va, s6, tau6)))
                    for g in groups:
                        feats = [f for f in feats_all if f not in groups[g]]
                        m2 = PilotModel(name, feats, seed=seed).fit(tr, tr.label.values)
                        s2 = m2.score(va)
                        tau2 = tau_fp_per_video(m2.score(cn_tr), cn_tr.video_id.values, 0.1, n_videos=n_cn_tr)
                        abl_rows.append(dict(fold=k, model=name, ablation=f"minus_{g}", **metrics(va, s2, tau2),
                                             **ev(va, s2, tau2, gts_va, None, syn=SYN, n_videos=n_vid_va)))
                        oof_abl.setdefault((name, f"minus_{g}"), np.full(len(df), np.nan))[va_m] = s2
                        m3 = PilotModel(name, groups[g], seed=seed).fit(tr, tr.label.values)
                        s3 = m3.score(va)
                        tau3 = tau_fp_per_video(m3.score(cn_tr), cn_tr.video_id.values, 0.1, n_videos=n_cn_tr)
                        abl_rows.append(dict(fold=k, model=name, ablation=f"only_{g}", **metrics(va, s3, tau3)))
                    for g in list(groups) + ["all"]:
                        va_sh = shuffle_groups(va, list(groups) if g == "all" else [g], seed=seed, group_map=groups)
                        s4 = m.score(va_sh)
                        abl_rows.append(dict(fold=k, model=name, ablation=f"shuffle_{g}", **metrics(va, s4, tau)))
                    # learned score + hard gate (v1b ok) ; hard gate alone
                    if ORC:
                        continue
                    ok, _ = rule_v1b(va)
                    s5 = np.where(ok, s_va, s_va.min() - 1)
                    abl_rows.append(dict(fold=k, model=name, ablation="plus_hard_gate", **metrics(va, s5, tau),
                                         **ev(va, s5, tau, gts_va, None, syn=SYN, n_videos=n_vid_va)))
        print(f"fold {k} done", flush=True)
    R = pd.DataFrame(rows); R.to_csv(res_dir / "models.csv", index=False)
    (res_dir / "timing.json").write_text(json.dumps(dict(seconds=_time.time() - _t0, peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                                                         folds=a.folds, models=models, n_candidates=len(df))))
    # fold independence check: no scene in more than one val fold
    assert sum(len(f) for f in folds) == V.scene.nunique() and (fold_of >= 0).all(), "scene folds overlap or miss rows"
    pd.DataFrame(abl_rows).to_csv(res_dir / "ablation.csv", index=False)
    pd.to_pickle(dict(oof=oof, oof_abl=oof_abl, index=df[["video_id", "track", "kind", "t"] + (["row_id"] if ORC else [])], fold=fold_of), res_dir / "oof_scores.pkl")
    # --- single-feature signal analysis (dev-wide, descriptive)
    frows = []
    viol = df.label.values == "violation"
    cn = cn_normal(df)
    for f in feats_all:
        x = df[f].to_numpy(float)
        row = dict(feature=f, group=next(g for g, fs in groups.items() if f in fs),
                   missing_rate=float(np.nanmean(x)) if f in CTX["bits"] else float(np.isnan(x).mean()),   # I-23: bit rate
                   mean_viol=float(np.nanmean(x[viol])) if viol.any() else np.nan, mean_cn=float(np.nanmean(x[cn])) if cn.any() else np.nan,
                   auroc_viol_vs_cn=auroc(viol[viol | cn], np.nan_to_num(x[viol | cn])) if viol.any() and cn.any() else np.nan)
        for cause in ["occlusion_return", "exit", "carried", "tracker_miss"]:
            mc = cn & (df.cause.values == cause)
            row[f"auroc_vs_{cause}"] = auroc(viol[viol | mc], np.nan_to_num(x[viol | mc])) if mc.any() and viol.any() else np.nan
        for ty in ("D", "A", "R"):
            mt = df.kind.values == ty
            row[f"mean_{ty}"] = float(np.nanmean(x[mt])) if mt.any() else np.nan
        if ORC:
            for st_ in ORACLE_STRATA:
                ms = stratum_mask(df, st_)
                row[f"auroc_{st_}"] = auroc(viol[ms], np.nan_to_num(x[ms]))
        frows.append(row)
    pd.DataFrame(frows).to_csv(res_dir / "features.csv", index=False)
    # --- scene bootstrap on OOF scores
    brows, prows = [], []
    n_cn_all = int((V.subset == "CN").sum())

    vids_by_scene = {sc: list(g.video_id) for sc, g in V.groupby("scene")}
    n_by_scene = {sc: ((g.subset == "CN").sum(), (g.subset == "HN").sum()) for sc, g in V.groupby("scene")}
    all_scenes = V.scene.unique()

    def em_scenes(dd, ss, tau):                          # dd from scene_bootstrap(with_copies=True)
        pk = dd.attrs["picks"]
        g_ = {f"{v}#{i}": gts[v] for i, sc in enumerate(pk) for v in vids_by_scene[sc] if v in gts}
        nv = dict(CN=int(sum(n_by_scene[sc][0] for sc in pk)), HN=int(sum(n_by_scene[sc][1] for sc in pk)))
        return event_metrics(dd, ss, tau, g_, None, syn=SYN, n_videos=nv)

    def boot_model(name):
        s = oof[name]
        assert np.isfinite(s).all(), name
        cnm = (df.subset == "CN").values
        tau = tau_fp_per_video(s[cnm], df.video_id.values[cnm], 0.1, n_videos=n_cn_all)    # OOF scores (dev-wide)
        fns = [("auroc_viol_vs_cn", lambda dd, ss: candidate_metrics(dd, ss, tau)["auroc_viol_vs_cn"], {}),
               ("ap_viol_vs_cn", lambda dd, ss: candidate_metrics(dd, ss, tau)["ap_viol_vs_cn"], {})]
        if ORC:
            fns += [(c, lambda dd, ss, c=c: oracle_metrics(dd, ss)[c], {})
                    for c in STRATUM_METRICS]
        else:
            fns += [(c, lambda dd, ss, c=c: em_scenes(dd, ss, tau)[c], dict(scenes=all_scenes, with_copies=True))
                    for c in ("joint_ap", "temporal_hit_tc")]
        rows_ = []
        for metric, fn, kw in fns:
            mean, lo, hi = scene_bootstrap(df, s, fn, n=a.boot, **kw)
            rows_.append(dict(model=name, metric=metric, mean=mean, lo=lo, hi=hi, n_scenes=len(all_scenes) if kw else df.scene.nunique(),
                              n_viol=int(viol.sum())))
        return rows_

    def boot_pair(a_, b_):
        sa, sb = [oof[x] if x in oof else oof_abl[tuple(x.split(":"))] for x in (a_, b_)]
        fns = [(c, lambda dd, ss, c=c: candidate_metrics(dd, ss, 0.0)[c]) for c in ("auroc_viol_vs_cn", "ap_viol_vs_cn")]
        if ORC:
            fns += [(c, lambda dd, ss, c=c: oracle_metrics(dd, ss)[c])
                    for c in STRATUM_METRICS]
        rows_ = []
        for metric, fn in fns:
            mean, lo, hi, p_le = paired_scene_bootstrap(df, sa, sb, fn, n=a.boot)
            rows_.append(dict(a=a_, b=b_, metric=metric, diff_mean=mean, lo=lo, hi=hi, p_diff_le_0=p_le, n_scenes=df.scene.nunique(), n_viol=int(viol.sum())))
        return rows_
    if not a.fast:
        from joblib import Parallel, delayed
        pairs = [(x, y) for x, y in (ORACLE_PAIRS if ORC else PAIRS) if x in oof and y in oof]
        base = next(iter(CTX["sets"]))                     # set contrasts (T16) and full vs full-without-one-group
        for h in ("supervised", "mlp"):
            pairs += [(f"{h}:set_{x}", f"{h}:set_{y}") for x, y in (("base+raft", base), ("base+dino", base), ("base+raft+dino", "base+raft"))
                      if x in sets_avail and y in sets_avail]
            pairs += [(h, f"{h}:minus_{g}") for g in groups]
        # threads would share the GIL; loky needs picklable closures (cloudpickle handles these)
        for res in Parallel(n_jobs=a.jobs)([delayed(boot_model)(m) for m in models] + [delayed(boot_pair)(x, y) for x, y in pairs]):
            (prows if "a" in res[0] else brows).extend(res)
    pd.DataFrame(brows).to_csv(res_dir / "bootstrap.csv", index=False)
    pd.DataFrame(prows).to_csv(res_dir / "paired_bootstrap.csv", index=False)
    # --- roundtrip: reload fold-0 models in a fresh process and compare scores on the fold-0 val table
    va0 = df[df.scene.isin(folds[0])].reset_index(drop=True)
    for ty in ("D", "A", "R"):
        va0[f"is_{ty}"] = (va0.kind == ty).astype(float)
    va0.to_pickle(res_dir / "_roundtrip_val.pkl")
    rt = {}
    for name in models:
        if name in ("rule_v1b", "v2_cvp", "videomae_window", "supervised_plus_vm"):
            continue
        ck = log_root / name / "fold_0" / f"seed_{seeds[0]}" / "best_checkpoint.joblib"
        ref = mem_scores[name]                        # I-13: the scores of the model as trained, before saving
        code = (f"import sys,numpy as np,pandas as pd; sys.path.insert(0,'.'); from matter.pilot import PilotModel; "
                f"m=PilotModel.load(r'{ck}'); d=pd.read_pickle(r'{res_dir / '_roundtrip_val.pkl'}'); "
                f"np.save(r'{res_dir / '_rt.npy'}', m.score(d))")
        subprocess.run([sys.executable, "-c", code], check=True, cwd=str(Path(__file__).resolve().parents[1]))
        other = np.load(res_dir / "_rt.npy")
        rt[name] = dict(max_abs_diff=float(np.max(np.abs(other - ref))), ok=bool(np.allclose(other, ref, atol=1e-6)))
    (res_dir / "roundtrip.json").write_text(json.dumps(rt, indent=1))
    show = ["auroc_viol_vs_cn", "ap_viol_vs_cn"] + (STRATUM_METRICS if ORC else ["joint_ap", "temporal_hit_tc", "fp_per_video_CN"])
    print(R.groupby("model")[show].mean().round(3).to_string())
    print("roundtrip:", rt)
    print("wrote", res_dir)


if __name__ == "__main__":
    main()
