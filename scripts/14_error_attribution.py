"""Event-level evidence sheet for human cause attribution (AI first guess -> human check).

Every trusted R-full event gets its confidence components, interaction context and a first-guess cause
(tracking / depth_scale / level_measurement / interaction / candidate_violation). The reviewer fills
the human columns; the report then states what share of false alarms are perception errors.
Default split is val; use --split test only after all settings are frozen.
"""
import pickle
import pandas as pd
from _common import parser, setup, videos, load_all_series, work_dir
from matter.diagnostics import event_evidence, auto_attribution

p = parser(__doc__)
p.add_argument("--split", default="val")
p.add_argument("--max-per-subset", type=int, default=60)
a, cfg = setup(p)
V = videos(cfg)
V = V[(V.split == a.split) & V.subset.isin(["P", "HN", "CN"])]
ev = pickle.load(open(work_dir(cfg, "results") / "rule_events.pkl", "rb"))
tau_c = ev["chosen"]["R-full"]["tau_c"]
data = load_all_series(cfg, V.video_id)
rows = []
for _, r in V.iterrows():
    d = data.get(r.video_id)
    if d is None:
        continue
    objs = {o.obj: o for o in d["objs"]}
    for e in ev["events"]["R-full"].get(r.video_id, []):
        if e.C < tau_c:
            continue
        x = event_evidence(e, objs[e.obj], d["stats"])
        x.update(subset=r.subset, caption=r.get("caption"), first_guess_cause=auto_attribution(x),
                 human_cause="", human_note="")
        rows.append(x)
df = pd.DataFrame(rows)
if df.empty:
    raise SystemExit(f"no trusted R-full events in split '{a.split}' (tau_C={tau_c})")
df = df.sort_values("Z", ascending=False).groupby("subset").head(a.max_per_subset)
f = work_dir(cfg, "results") / f"event_attribution_{a.split}.csv"
df.to_csv(f, index=False, encoding="utf-8-sig")
print(df.groupby(["subset", "first_guess_cause"]).size().unstack(fill_value=0))
print(f"-> {f}")
