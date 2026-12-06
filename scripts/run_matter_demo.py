"""Audit one video: video + caption -> JSON with the verdict (violation / consistent / unknown), events
(object, material, pattern, time, Z, C, first-guess cause), interactions, checkable patterns and coverage.
Needs calibrated thresholds (scripts/06_calibrate.py) or --thresholds pointing to a released file."""
import json
import pickle
from _common import parser, setup, wd
from matter.pipeline import Models, perceive, measure
from matter.engine.core import video_score, resolve
from matter.engine.rules import run_objects
from matter.diagnostics import event_evidence, auto_attribution

p = parser(__doc__)
p.add_argument("video")
p.add_argument("--caption", required=True)
p.add_argument("--tau-c", type=float, default=None)
p.add_argument("--thresholds", default=None)
a, cfg = setup(p)
th = pickle.load(open(a.thresholds or wd(cfg, "calib") / "thresholds_mat.pkl", "rb"))
tau_c = a.tau_c
if tau_c is None:
    try:
        tau_c = pickle.load(open(wd(cfg, "results") / "rule_events.pkl", "rb"))["chosen"]["R-full"]["tau_c"]
    except FileNotFoundError:
        tau_c = 0.5
row = dict(video_id="demo", video_path=a.video, caption=a.caption)
out = measure(row, perceive(row, Models(cfg), cfg), cfg)
evs, conf, chk, _, exempt = run_objects(out["objs"], th, cfg, "R-full")
score, cov = video_score(evs, conf, tau_c)
objs = {o.obj: o for o in out["objs"]}
events = []
ev_tr, ev_un = resolve(evs, tau_c)                 # merged windows split at τ_C (code review 12/06)
for e, ok in [(e, True) for e in ev_tr] + [(e, False) for e in ev_un]:
    d = event_evidence(e, objs[e.obj], out["stats"])
    d.update(first_guess_cause=auto_attribution(d), trusted=ok)
    events.append(d)
verdict = "unknown" if score != score else ("violation" if any(e["trusted"] for e in events) else "consistent")
print(json.dumps(dict(verdict=verdict, score=score, tau_c=tau_c, coverage=cov, exempt_objects=exempt,
                      checkable=sorted(chk), objects=[(o.obj, o.material) for o in out["objs"]],
                      interactions=out["relations"], events=events), indent=2, ensure_ascii=False, default=float))
