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
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from _common import parser, setup, videos, EVAL_SUBSETS  # noqa: E402
from matter.config import work_dir  # noqa: E402
from matter.context import FEATURES, GROUPS, MISSING_BITS, gt_all_patterns  # noqa: E402
from matter.eval.rave import load_synonyms  # noqa: E402
from matter.pilot import (PilotModel, HISTORY, rule_v1b, auroc, ap, brier_ece, tau_fp_per_video, candidate_metrics,  # noqa: E402
                          event_metrics, scene_bootstrap, shuffle_groups, write_log, _sigmoid, SOURCE,
                          evidence_reliability, selective_metrics, FEATURE_SETS, DINO_FEATURES, tau_inner_oof,
                          paired_scene_bootstrap)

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


def feats_for(name):
    if name == "videomae_window":
        return ["vm_logit", "vm_missing"]
    if name == "supervised_plus_vm":
        return FEATURES + ["vm_logit", "vm_missing"]
    if name in ("history_only", "supervised_history"):
        return HISTORY
    if name == "missing_only":
        return MISSING_BITS
    if name == "type_len_only":
        return ["is_D", "is_A", "is_R", "run_len_pre", "gap_len"]
    return FEATURES


def scene_folds(df, k, seed=0):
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
            nm = d[(d.label == "normal") & (d.subset == "CN")]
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
    m.save(log_dir / "best_checkpoint.joblib", extra=dict(train_videos=sorted(tr.video_id.unique())))
    return m, s_va, summ


def main():
    p = parser("pilot models")
    p.add_argument("--split", default="dev")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seeds", default="0")
    p.add_argument("--boot", type=int, default=300)
    p.add_argument("--fast", action="store_true", help="skip gmm and bootstrap")
    p.add_argument("--table", default="candidates", help="candidates (auto D/A/R, 62) | oracle (GT-time-conditioned, 70)")
    p.add_argument("--allow-vm-leak", action="store_true", help="report M2/M4 although the e3 VideoMAE logits are in-sample on dev (audit I-02)")
    a, cfg = setup(p)
    pd_ = work_dir(cfg, "pilot")
    df = pd.read_pickle(pd_ / f"{a.table}_{a.split}.pkl")
    assert not (df.split == "test").any()
    # every dev video (also those without candidates): denominators for FP/video and event recall (I-11, I-12)
    V = videos(cfg)
    V = V[V.split.isin(["train", "val"] if a.split == "dev" else [a.split]) & V.subset.isin(EVAL_SUBSETS)]
    assert not (V.split == "test").any()
    out_root = work_dir(cfg, "pilot") if a.table == "candidates" else work_dir(cfg, "pilot", a.table)   # separate per table
    for ty in ("D", "A", "R"):
        df[f"is_{ty}"] = (df.kind == ty).astype(float)
    st = np.load(pd_ / f"steps_{a.split}.npz", allow_pickle=True)
    steps_all, vid_order = st["steps"], st["video_ids"]
    vid_of_step = vid_order[steps_all[:, 0].astype(int)] if len(steps_all) else np.array([])
    vid_index = {v: i for i, v in enumerate(vid_order)}
    df["vid_idx"] = df.video_id.map(vid_index).fillna(-1).astype(int)
    gts = gts_from(cfg, V.video_id.unique())
    SYN = load_synonyms(Path("configs/rave_synonyms.yaml")) if Path("configs/rave_synonyms.yaml").exists() else {}
    res_dir = out_root / "results"; res_dir.mkdir(parents=True, exist_ok=True)
    models = [m for m in MODELS if not (a.fast and m == "gmm")]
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
    if not vm.exists() or not a.allow_vm_leak:
        print("M2 (videomae_window) and M4 (supervised_plus_vm) NOT RUN (N/A): "
              + ("no results/m0_sw_<split>.csv" if not vm.exists() else "e3 logits are in-sample on dev (audit I-02); pass --allow-vm-leak to report them as leaked"))
        models = [m for m in models if m not in ("videomae_window", "supervised_plus_vm")]
    dino_f = pd_ / f"candidates_{a.split}_dino.pkl"
    if dino_f.exists():
        D = pd.read_pickle(dino_f)[["video_id", "track", "kind", "t"] + DINO_FEATURES]
        df = df.merge(D, on=["video_id", "track", "kind", "t"], how="left")
        df[DINO_FEATURES] = df[DINO_FEATURES].fillna({f: (1.0 if f == "dino_missing" else 0.0) for f in DINO_FEATURES})
        print(f"DINO features attached ({int((df.dino_missing == 0).sum())}/{len(df)} candidates)")
    else:
        df["dino_missing"] = 1.0
        for f in DINO_FEATURES:
            if f not in df:
                df[f] = 0.0
    sets_avail = {k: v for k, v in FEATURE_SETS.items() if "dino" not in k or dino_f.exists()}
    rel = evidence_reliability(df)
    import time as _time, resource
    _t0 = _time.time()
    folds = scene_folds(df, a.folds)
    seeds = [int(s) for s in a.seeds.split(",")]
    rows, abl_rows = [], []
    oof = {m: np.full(len(df), np.nan) for m in models}
    oof_abl: dict = {}
    mem_scores = {}                                   # fold-0 in-memory val scores for the roundtrip check (I-13)
    log_root = out_root / "training_logs"
    for k, val_scenes in enumerate(folds):
        va_m = df.scene.isin(val_scenes).values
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
                cm = candidate_metrics(va, s_va, tau)
                cm.update(selective_metrics(va, s_va, rel[va_m], tau))
                # reliability validity: does r predict whether the decision at tau is correct? (labelled CN/viol only)
                lab = va.label.values
                lm = ((lab == "violation") | ((lab == "normal") & (va.subset.values == "CN")))
                correct = ((s_va > tau).astype(int) == (lab == "violation").astype(int))[lm]
                cm["rel_auroc_correct"] = auroc(correct.astype(int), rel[va_m][lm]) if len(np.unique(correct)) == 2 else np.nan
                em = event_metrics(va, s_va, tau, gts_va, None, syn=SYN, n_videos=n_vid_va)
                rows.append(dict(fold=k, seed=seed, model=name, tau=tau, **summ, **cm, **em))
                if seed == seeds[0]:
                    oof[name][va_m] = s_va
                # --- 4-way feature-set comparison (same candidates / folds / head): base35, +raft, +dino, +both
                if name in ("supervised", "mlp", "shrink_gauss") and seed == seeds[0]:
                    for fs_name, fs in sets_avail.items():
                        m7 = PilotModel(name, fs, seed=seed).fit(tr, tr.label.values)
                        s7 = m7.score(va)
                        tau7 = tau_fp_per_video(m7.score(cn_tr), cn_tr.video_id.values, 0.1, n_videos=n_cn_tr)   # ablations: in-sample tau (cost), flagged
                        abl_rows.append(dict(fold=k, model=name, ablation=f"set_{fs_name}", tau_method="train_in_sample", **candidate_metrics(va, s7, tau7),
                                             **event_metrics(va, s7, tau7, gts_va, None, syn=SYN, n_videos=n_vid_va)))
                # --- ablations on the two main learned models
                if name in ("shrink_gauss", "supervised", "mlp") and seed == seeds[0]:
                    for src, fs in SOURCE.items():
                        feats = [f for f in FEATURES if f not in fs]
                        if len(feats) == len(FEATURES):          # source absent from the base vector (e.g. dino)
                            continue
                        m6 = PilotModel(name, feats, seed=seed).fit(tr, tr.label.values)
                        s6 = m6.score(va)
                        tau6 = tau_fp_per_video(m6.score(cn_tr), cn_tr.video_id.values, 0.1, n_videos=n_cn_tr)
                        abl_rows.append(dict(fold=k, model=name, ablation=f"minus_src_{src}", **candidate_metrics(va, s6, tau6)))
                    for g in GROUPS:
                        feats = [f for f in FEATURES if f not in GROUPS[g]]
                        m2 = PilotModel(name, feats, seed=seed).fit(tr, tr.label.values)
                        s2 = m2.score(va)
                        tau2 = tau_fp_per_video(m2.score(cn_tr), cn_tr.video_id.values, 0.1, n_videos=n_cn_tr)
                        abl_rows.append(dict(fold=k, model=name, ablation=f"minus_{g}", **candidate_metrics(va, s2, tau2),
                                             **event_metrics(va, s2, tau2, gts_va, None, syn=SYN, n_videos=n_vid_va)))
                        oof_abl.setdefault((name, f"minus_{g}"), np.full(len(df), np.nan))[va_m] = s2
                        m3 = PilotModel(name, GROUPS[g], seed=seed).fit(tr, tr.label.values)
                        s3 = m3.score(va)
                        tau3 = tau_fp_per_video(m3.score(cn_tr), cn_tr.video_id.values, 0.1, n_videos=n_cn_tr)
                        abl_rows.append(dict(fold=k, model=name, ablation=f"only_{g}", **candidate_metrics(va, s3, tau3)))
                    for g in list(GROUPS) + ["all"]:
                        va_sh = shuffle_groups(va, list(GROUPS) if g == "all" else [g], seed=seed)
                        s4 = m.score(va_sh)
                        abl_rows.append(dict(fold=k, model=name, ablation=f"shuffle_{g}", **candidate_metrics(va, s4, tau)))
                    # learned score + hard gate (v1b ok) ; hard gate alone
                    ok, _ = rule_v1b(va)
                    s5 = np.where(ok, s_va, s_va.min() - 1)
                    abl_rows.append(dict(fold=k, model=name, ablation="plus_hard_gate", **candidate_metrics(va, s5, tau),
                                         **event_metrics(va, s5, tau, gts_va, None, syn=SYN, n_videos=n_vid_va)))
        print(f"fold {k} done", flush=True)
    R = pd.DataFrame(rows); R.to_csv(res_dir / "models.csv", index=False)
    (res_dir / "timing.json").write_text(json.dumps(dict(seconds=_time.time() - _t0, peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                                                         folds=a.folds, models=models, n_candidates=len(df))))
    # fold independence check: no scene in more than one val fold
    assert sum(len(f) for f in folds) == df.scene.nunique(), "scene folds overlap"
    pd.DataFrame(abl_rows).to_csv(res_dir / "ablation.csv", index=False)
    pd.to_pickle(dict(oof=oof, oof_abl=oof_abl, index=df[["video_id", "track", "kind", "t"]]), res_dir / "oof_scores.pkl")
    # --- single-feature signal analysis (dev-wide, descriptive)
    frows = []
    viol = df.label.values == "violation"
    cn = (df.label.values == "normal") & (df.subset.values == "CN")
    for f in FEATURES:
        x = df[f].to_numpy(float)
        row = dict(feature=f, group=next(g for g, fs in GROUPS.items() if f in fs),
                   missing_rate=float(np.nanmean(x)) if f in MISSING_BITS else float(np.isnan(x).mean()),   # I-23: bit rate
                   mean_viol=float(np.nanmean(x[viol])) if viol.any() else np.nan, mean_cn=float(np.nanmean(x[cn])) if cn.any() else np.nan,
                   auroc_viol_vs_cn=auroc(viol[viol | cn], np.nan_to_num(x[viol | cn])) if viol.any() and cn.any() else np.nan)
        for cause in ["occlusion_return", "exit", "carried", "tracker_miss"]:
            mc = cn & (df.cause.values == cause)
            row[f"auroc_vs_{cause}"] = auroc(viol[viol | mc], np.nan_to_num(x[viol | mc])) if mc.any() and viol.any() else np.nan
        for ty in ("D", "A", "R"):
            mt = df.kind.values == ty
            row[f"mean_{ty}"] = float(np.nanmean(x[mt])) if mt.any() else np.nan
        frows.append(row)
    pd.DataFrame(frows).to_csv(res_dir / "features.csv", index=False)
    # --- scene bootstrap on OOF scores
    brows, prows = [], []
    scene_of = dict(zip(V.video_id, V.scene))
    n_cn_all = int((V.subset == "CN").sum())

    def em_scenes(dd, ss, tau):
        sc = set(dd.scene)
        g_ = {v: g for v, g in gts.items() if scene_of.get(v) in sc}
        nv = {s_: int(((V.subset == s_) & V.scene.isin(sc)).sum()) for s_ in ("CN", "HN")}
        return event_metrics(dd, ss, tau, g_, None, syn=SYN, n_videos=nv)
    if not a.fast:
        taus = {}
        for name in models:
            s = oof[name]
            ok = np.isfinite(s)
            d = df[ok].reset_index(drop=True); s = s[ok]
            cnm = (d.subset == "CN").values
            tau = tau_fp_per_video(s[cnm], d.video_id.values[cnm], 0.1, n_videos=n_cn_all)    # OOF scores (dev-wide)
            taus[name] = tau
            for metric, fn in [("auroc_viol_vs_cn", lambda dd, ss, t=tau: candidate_metrics(dd, ss, t)["auroc_viol_vs_cn"]),
                               ("joint_ap", lambda dd, ss, t=tau: em_scenes(dd, ss, t)["joint_ap"]),
                               ("temporal_hit_tc", lambda dd, ss, t=tau: em_scenes(dd, ss, t)["temporal_hit_tc"])]:
                mean, lo, hi = scene_bootstrap(d, s, fn, n=a.boot)
                brows.append(dict(model=name, metric=metric, mean=mean, lo=lo, hi=hi, n_scenes=d.scene.nunique(),
                                  n_viol=int((d.label == "violation").sum())))
        # paired contrasts on the same scene resamples (I-15)
        for a_, b_ in PAIRS:
            if a_ not in oof or b_ not in oof:
                continue
            ok = np.isfinite(oof[a_]) & np.isfinite(oof[b_])
            d = df[ok].reset_index(drop=True)
            for metric, fn in [("auroc_viol_vs_cn", lambda dd, ss: candidate_metrics(dd, ss, 0.0)["auroc_viol_vs_cn"]),
                               ("ap_viol_vs_cn", lambda dd, ss: candidate_metrics(dd, ss, 0.0)["ap_viol_vs_cn"])]:
                mean, lo, hi, p_le = paired_scene_bootstrap(d, oof[a_][ok], oof[b_][ok], fn, n=a.boot)
                prows.append(dict(a=a_, b=b_, metric=metric, diff_mean=mean, lo=lo, hi=hi, p_diff_le_0=p_le,
                                  n_scenes=d.scene.nunique(), n_viol=int((d.label == "violation").sum())))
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
    print(R.groupby("model")[["auroc_viol_vs_cn", "ap_viol_vs_cn", "joint_ap", "temporal_hit_tc", "fp_per_video_CN"]].mean().round(3).to_string())
    print("roundtrip:", rt)
    print("wrote", res_dir)


if __name__ == "__main__":
    main()
