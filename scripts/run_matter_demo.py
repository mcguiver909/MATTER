"""Audit one video: video + caption -> JSON with events (object, time, pattern, Z, C, first-guess cause),
interactions and coverage. Needs calibrated thresholds (scripts/06_calibrate.py)."""
import json
import pickle
from _common import parser, setup, work_dir
from matter.pipeline import Models, perceive, measure
from matter.engine.core import detect, video_score, checkable
from matter.diagnostics import event_evidence, auto_attribution

p = parser(__doc__)
p.add_argument("video")
p.add_argument("--caption", required=True)
p.add_argument("--tau-c", type=float, default=0.5)
a, cfg = setup(p)
th = pickle.load(open(work_dir(cfg, "calib") / "thresholds_mat.pkl", "rb"))
row = dict(video_id="demo", video_path=a.video, caption=a.caption)
out = measure(row, perceive(row, Models(cfg), cfg), cfg)
events, conf, chk = [], [], set()
for s in out["objs"]:
    e, c = detect(s, th, cfg)
    conf += c
    chk |= checkable(s, th, cfg)
    for x in e:
        d = event_evidence(x, s, out["stats"])
        d["first_guess_cause"] = auto_attribution(d)
        d["trusted"] = bool(x.C >= a.tau_c)
        events.append(d)
score, cov = video_score([x for s in out["objs"] for x in detect(s, th, cfg)[0]], conf, a.tau_c)
verdict = "unknown" if score != score else ("violation" if any(e["trusted"] for e in events) else "consistent")
print(json.dumps(dict(verdict=verdict, score=score, coverage=cov, checkable=sorted(chk),
                      objects=[(o.obj, o.material) for o in out["objs"]], interactions=out["relations"],
                      events=events), indent=2, ensure_ascii=False, default=float))
