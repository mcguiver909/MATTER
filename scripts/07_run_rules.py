"""Rule engines on every evaluation video: ladder R-agn -> R-mat-obs -> R-mat -> R-full, R-agn-strict / -loose,
R-pvb (PVBench R09 + R21 on the same SAM output) and R-pvb-cal (PVBench-style checks on MATTER measurements
with calibrated limits). Video-score ablations for R-full: top-3 mean and event count (plan §4.3).

Selection on validation only (plan §4.3 roles): τ_C ∈ {0.3, 0.5, 0.7} per engine (and α for R-agn, "one
threshold optimised on validation") by val E3 AUROC with Unknown = 0; τ_video per engine at FPR <= 10% on CN-val.
With --set from 06 --crossfit, CN-val scores for τ_video come from the fold that did not see them.
"""
import pickle
import numpy as np
import pandas as pd
from _common import parser, setup, videos, load_all_series, wd, EVAL_SUBSETS
from matter.engine.rules import (run_variant, pvb_video_score, pvb_r09, pvb_r21, pvb_cal_scores, AGN_ALPHA_GRID,
                                 FAMILY, z_tie_rate)
from matter.eval.metrics import auroc, unknown_as_zero, threshold_at_fpr
from matter.engine.core import trusted

a, cfg = setup(parser(__doc__))
V = videos(cfg)
V = V[V.subset.isin(EVAL_SUBSETS)]
data = load_all_series(cfg, V.video_id)
V = V[V.video_id.isin(data)].copy()
V["y"] = (V.subset == "P").astype(int)
objs = {v: data[v]["objs"] for v in V.video_id}
cal = wd(cfg, "calib")
TH = {f.stem.replace("thresholds_", ""): pickle.load(open(f, "rb")) for f in cal.glob("thresholds_*.pkl")}
folds = pickle.load(open(cal / "crossfit_folds.pkl", "rb")) if (cal / "crossfit_folds.pkl").exists() else None
val, cnval = V[V.split == "val"], V[(V.split == "val") & (V.subset == "CN")]
tau_grid = cfg["engine"]["tau_c_candidates"]


def val_auc(name, fam, tc):
    res = run_variant(name, {v: objs[v] for v in val.video_id}, TH[fam], cfg, tc)
    return auroc(val.y, unknown_as_zero([res[v]["score"] for v in val.video_id]))


def cn_val_scores(name, fam, tc):
    if folds is None or f"{fam}_fold0" not in TH:
        res = run_variant(name, {v: objs[v] for v in cnval.video_id}, TH[fam], cfg, tc)
        return [res[v]["score"] for v in cnval.video_id]
    sc = []
    for v, s in zip(cnval.video_id, cnval.scene):
        th = TH[f"{fam}_fold{folds[s]}"]          # fold calibrated without this scene
        sc.append(run_variant(name, {v: objs[v]}, th, cfg, tc)[v]["score"])
    return sc


rows, chosen, events, confs = [], {}, {}, {}
engines = {"R-agn": [f"agn@{al}" for al in AGN_ALPHA_GRID], "R-agn-strict": ["agn_strict"], "R-agn-loose": ["agn_loose"],
           "R-mat-obs": ["pooled"], "R-mat": ["mat"], "R-full": ["mat"], "R-exist": ["mat"]}   # R-exist: prereg §17
if "mat_cnhn" in TH:                                  # G1 (supplementary): θ from CN+HN train (06 --secondary)
    engines["R-full-cnhn"] = ["mat_cnhn"]
for name, fams in engines.items():
    best = max(((fam, tc, val_auc(name, fam, tc)) for fam in fams for tc in tau_grid), key=lambda x: x[2])
    fam, tc, auc = best
    modes = ("max", "top3", "count") if name == "R-full" else ("max",)
    for mode in modes:
        res = run_variant(name, objs, TH[fam], cfg, tc, mode)
        label = name if mode == "max" else f"{name}[{mode}]"
        tau_v = threshold_at_fpr(unknown_as_zero(cn_val_scores(name, fam, tc) if mode == "max" else
                                                 [res[v]["score"] for v in cnval.video_id]), cfg["engine"]["target_fpr_cn"])
        ev_all = [e for v in V.video_id for e in res[v]["events"]]
        tr_ev = trusted(ev_all, tc)
        chosen[label] = dict(family=fam, tau_c=tc, tau_video=tau_v, val_auroc=auc, z_tie_rate=z_tie_rate(tr_ev, TH[fam]),
                             # existence events share one Z per (material, kind) -> many ties in the max-Z score
                             discrete_share=float(np.mean([e.source == "discrete" for e in tr_ev])) if tr_ev else 0.0)
        for v in V.video_id:
            r = res[v]
            rows.append(dict(video_id=v, model=label, score=r["score"], unknown=not np.isfinite(r["score"]),
                             q1_segments=r["q1_segments"], checkable="|".join(sorted(r["checkable"])), **r["coverage"]))
        if mode == "max":
            events[name] = {v: res[v]["events"] for v in V.video_id}
            confs[name] = {v: res[v]["check_conf"] for v in V.video_id}
    print(f"{name}: family={fam}, tau_C={tc}, val AUROC={auc:.3f}, tau_video={chosen[name]['tau_video']:.3f}")

pc = TH.get("pvb_cal", {})
for v in V.video_id:
    pv = data[v]["pvb"]
    sc = pvb_video_score(pvb_r09(pv["boxes_px"], pv["frame_area"]), pvb_r21(pv["areas_px"], pv.get("id_switches", 0)))
    rows.append(dict(video_id=v, model="R-pvb", score=sc, unknown=not np.isfinite(sc)))
    r = pvb_cal_scores(data[v]["objs"], data[v].get("counts", {}), pc)
    rows.append(dict(video_id=v, model="R-pvb-cal", score=r["score"], unknown=not np.isfinite(r["score"])))
for m in ("R-pvb", "R-pvb-cal"):
    s = [x["score"] for x in rows if x["model"] == m and x["video_id"] in set(cnval.video_id)]
    chosen[m] = dict(tau_video=threshold_at_fpr(unknown_as_zero(s), cfg["engine"]["target_fpr_cn"]))
out = pd.DataFrame(rows).merge(V[["video_id", "scene", "subset", "split", "y", "model", "view", "duration"]
                                 if "duration" in V else ["video_id", "scene", "subset", "split", "y", "model", "view"]]
                               .rename(columns={"model": "gen_model"}), on="video_id", how="left")
out.to_pickle(wd(cfg, "results") / "rule_scores.pkl")
pickle.dump(dict(chosen=chosen, events=events, check_conf=confs), open(wd(cfg, "results") / "rule_events.pkl", "wb"))
pd.DataFrame(chosen).T.to_csv(wd(cfg, "results") / "rule_settings.csv")
print(pd.DataFrame(chosen).T)
