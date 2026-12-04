"""Per-video feature vectors for the fusion head: f_MATTER (41), Raw-q (21), Raw-q+ (48)."""
import pickle
import numpy as np
from _common import parser, setup, videos, load_all_series, work_dir
from matter.engine.core import detect, checkable
from matter.features import matter_features, raw_q_features, raw_q_plus_features

a, cfg = setup(parser(__doc__))
V = videos(cfg)
V = V[V.subset.isin(["P", "HN", "CN", "P_out", "U"])]
data = load_all_series(cfg, V.video_id)
th = pickle.load(open(work_dir(cfg, "calib") / "thresholds_mat.pkl", "rb"))
tau_c = pickle.load(open(work_dir(cfg, "results") / "rule_events.pkl", "rb"))["chosen"]["R-full"]["tau_c"]
ids, F41, F21, F48 = [], [], [], []
for v, d in data.items():
    ev, conf, chk = [], [], set()
    for s in d["objs"]:
        e, c = detect(s, th, cfg)
        ev += e
        conf += c
        chk |= checkable(s, th, cfg)
    ids.append(v)
    F41.append(matter_features(d["objs"], ev, conf, chk, d["duration"], d["stats"], tau_c))
    F21.append(raw_q_features(d["objs"], cfg))
    F48.append(raw_q_plus_features(d["objs"], conf, d["duration"], d["stats"], cfg, tau_c))
np.savez(work_dir(cfg, "features") / "rule_features.npz", ids=np.array(ids), matter=np.stack(F41),
         raw_q=np.stack(F21), raw_q_plus=np.stack(F48))
print(f"features for {len(ids)} videos (tau_C={tau_c})")
