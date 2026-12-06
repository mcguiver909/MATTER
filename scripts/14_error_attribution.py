"""Event-level evidence sheet for cause attribution (AI first guess -> human check), plan §5.3 failure cases.

Every trusted R-full event gets its confidence components, interaction context, measurement diagnostics and a
first-guess cause (tracking / depth_scale / level_measurement / interaction / candidate_violation). Missed P
videos (FN) and Unknown P videos are listed too, so the report can split failures into tracking failure,
material misclassification, context misjudgement and label ambiguity (plan §5.3). Default split: val; use
--split test only after all settings are frozen.
"""
import pickle
import numpy as np
import pandas as pd
from _common import parser, setup, videos, load_all_series, wd, EVAL_SUBSETS
from matter.diagnostics import event_evidence, auto_attribution
from matter.engine.core import trusted

p = parser(__doc__)
p.add_argument("--split", default="val")
p.add_argument("--max-per-subset", type=int, default=60)
a, cfg = setup(p)
V = videos(cfg)
V = V[(V.split == a.split) & V.subset.isin(EVAL_SUBSETS)]
R = wd(cfg, "results")
ev = pickle.load(open(R / "rule_events.pkl", "rb"))
scores = pd.read_pickle(R / "rule_scores.pkl")
rf = scores[scores.model == "R-full"].set_index("video_id")
tau_c, tau_v = ev["chosen"]["R-full"]["tau_c"], ev["chosen"]["R-full"]["tau_video"]
data = load_all_series(cfg, V.video_id)
rows = []
for _, r in V.iterrows():
    d = data.get(r.video_id)
    if d is None:
        continue
    objs = {o.obj: o for o in d["objs"]}
    s = rf.score.get(r.video_id, np.nan)
    outcome = "unknown" if not np.isfinite(s) else ("TP" if r.subset == "P" and s >= tau_v else "FN" if r.subset == "P"
                                                     else "FP" if s >= tau_v else "TN")
    for e in trusted(ev["events"]["R-full"].get(r.video_id, []), tau_c):
        if e.obj not in objs:
            continue
        x = event_evidence(e, objs[e.obj], d["stats"])
        x.update(subset=r.subset, outcome=outcome, caption=r.get("caption"), first_guess_cause=auto_attribution(x),
                 human_cause="", human_note="")
        rows.append(x)
    if outcome in ("FN", "unknown") and r.subset == "P":
        rows.append(dict(video_id=r.video_id, subset=r.subset, outcome=outcome, caption=r.get("caption"),
                         first_guess_cause="missed" if outcome == "FN" else "not_checkable",
                         **{k: d["stats"].get(k) for k in ("track_success", "occlusion_ratio", "bg_fail_ratio",
                                                            "unknown_ratio", "rigid_reject_ratio", "rigid_residual")},
                         human_cause="", human_note=""))
df = pd.DataFrame(rows)
if df.empty:
    raise SystemExit(f"nothing to attribute in split '{a.split}'")
df = df.sort_values("Z", ascending=False, na_position="last").groupby(["subset", "outcome"]).head(a.max_per_subset)
f = R / f"event_attribution_{a.split}.csv"
df.to_csv(f, index=False, encoding="utf-8-sig")
print(df.groupby(["outcome", "first_guess_cause"]).size().unstack(fill_value=0))
print(f"-> {f}")
