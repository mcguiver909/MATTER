"""Test-set evaluation (run once, after every setting is frozen on train/val).

Video level: AUROC (primary), AP, operating point at τ_video from CN-val (TPR, FPR_CN, FPR_HN, FPR_neg, BA),
TPR@FPR<=10% on the test ROC, scene bootstrap CIs and paired differences (supports / not shown / degradation).
Rules: Unknown counts as 0 for AUROC and the Unknown rate is reported; coverage curve for R-full.
Event level (E5, optional): --gt-events CSV with video_id,t,pattern,material.
"""
import json
import pickle
import numpy as np
import pandas as pd
from _common import parser, setup, videos, work_dir
from matter.eval.metrics import (auroc, ap, operating_point, tpr_at_fpr_curve, unknown_as_zero, threshold_at_fpr,
                                 scene_bootstrap, match_events)

p = parser(__doc__)
p.add_argument("--gt-events", default=None)
p.add_argument("--reference", default="M4")
a, cfg = setup(p)
V = videos(cfg)
R = work_dir(cfg, "results")
rules = pd.read_pickle(R / "rule_scores.pkl")
fus = pd.read_pickle(R / "fusion_scores.pkl") if (R / "fusion_scores.pkl").exists() else pd.DataFrame()
meta = V.set_index("video_id")
test = V[(V.split == "test") & V.subset.isin(["P", "HN", "CN"])].video_id.tolist()
cnval = V[(V.split == "val") & (V.subset == "CN")].video_id.tolist()
y = (meta.loc[test, "subset"] == "P").astype(int).to_numpy()
sub = meta.loc[test, "subset"].to_numpy()
scenes = meta.loc[test, "scene"].to_numpy()

scores, report = {}, {}
for m, g in rules.groupby("model"):
    g = g.set_index("video_id")
    s = unknown_as_zero(g.reindex(test).score)
    thr = threshold_at_fpr(unknown_as_zero(g.reindex(cnval).score), cfg["engine"]["target_fpr_cn"])
    scores[m] = s
    report[m] = dict(AUROC=auroc(y, s), AP=ap(y, s), TPR_at_FPR10=tpr_at_fpr_curve(y, s),
                     unknown_rate=float(g.reindex(test).unknown.mean()), **operating_point(y, s, sub, thr))
for m, g in fus.groupby("model") if len(fus) else []:
    per_seed, ops = [], []
    for seed, gs in g.groupby("seed"):
        t = gs[gs.split == "test"].set_index("video_id").reindex(test).score.to_numpy()
        v = gs[gs.split == "val"].set_index("video_id").reindex(cnval).score.to_numpy()
        per_seed.append(t)
        ops.append(dict(AUROC=auroc(y, t), AP=ap(y, t), TPR_at_FPR10=tpr_at_fpr_curve(y, t),
                        **operating_point(y, t, sub, threshold_at_fpr(v, cfg["engine"]["target_fpr_cn"]))))
    scores[m] = per_seed
    report[m] = {k: float(np.nanmean([o[k] for o in ops])) for k in ops[0] if k != "threshold"}
    report[m]["AUROC_seed_sd"] = float(np.std([o["AUROC"] for o in ops]))

res, diffs = scene_bootstrap(auroc, y, scores, scenes, n_boot=cfg["eval"]["bootstrap"])
for m in res:
    report[m]["AUROC_CI"] = [res[m]["lo"], res[m]["hi"]]
paired = {f"{a_} - {b_}": d for (a_, b_), d in diffs.items() if a.reference in (a_, b_) or {a_, b_} <= set(rules.model)}

# coverage curve for R-full: AUROC among videos whose trusted-window fraction >= c
rf = rules[rules.model == "R-full"].set_index("video_id").reindex(test)
cov = (rf.n_trusted / rf.n_windows.replace(0, np.nan)).fillna(0).to_numpy()
curve = []
for c in (0.0, 0.25, 0.5, 0.75, 0.9):
    keep = cov >= c
    if keep.sum() > 10 and len(np.unique(y[keep])) == 2:
        curve.append(dict(min_coverage=c, kept=float(keep.mean()), AUROC=auroc(y[keep], scores["R-full"][keep])))

out = dict(video=report, paired=paired, coverage_curve=curve)
if a.gt_events:
    gt = pd.read_csv(a.gt_events).to_dict("records")
    ev = pickle.load(open(R / "rule_events.pkl", "rb"))
    tau_c = ev["chosen"]["R-full"]["tau_c"]
    pred = [dict(video_id=e.video_id, t=e.t, pattern=e.pattern, material=e.material)
            for v in {g["video_id"] for g in gt} for e in ev["events"]["R-full"].get(v, [])
            if e.C >= tau_c and np.isfinite(e.Z)]
    out["events"] = {lvl: match_events(gt, pred, cfg["eval"]["match_tolerance_s"], lvl)
                     for lvl in ("time", "time+pattern", "time+pattern+object")}
json.dump(out, open(R / "test_report.json", "w"), indent=2, default=float)
print(pd.DataFrame(report).T.round(3).to_string())
for k, d in paired.items():
    print(f"{k}: {d['est']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}] {d['reading']}")
