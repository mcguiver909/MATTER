"""Per-video auxiliary vectors for the fusion head (plan §4.4 F table):
  matter (41, R-full engine)  m3 (41, R-mat engine)  qual (8)  raw_q (21)  raw_q_plus (48)
  ablations of f_MATTER (41 each, plan §5.3): abl_nomat, abl_noI, abl_noV6, abl_nocam, abl_nounknown
  cap (512, CLIP text embedding of the caption; GPU, --caption)
  liq1 (1, any liquid track; main liquid control M0+Liq)  mat4 (4, material presence; supplementary M0+Mat4)
Quality / coverage blocks come from check windows only, so matter, raw_q_plus and qual share identical values.
"""
import pickle
import numpy as np
from _common import parser, setup, videos, load_all_series, wd
from matter.engine.rules import run_objects, FAMILY
from matter.features import (matter_features, raw_q_features, raw_q_plus_features, qual_features,
                             material_presence)

p = parser(__doc__)
p.add_argument("--caption", action="store_true", help="also compute 512-d CLIP caption embeddings (GPU)")
a, cfg = setup(p)
V = videos(cfg)
V = V[V.subset.isin(["P", "P_unk", "HN", "CN", "P_out", "U"])]
data = load_all_series(cfg, V.video_id)
cal, res = wd(cfg, "calib"), wd(cfg, "results")
TH = {f.stem.replace("thresholds_", ""): pickle.load(open(f, "rb")) for f in cal.glob("thresholds_*.pkl")}
chosen = pickle.load(open(res / "rule_events.pkl", "rb"))["chosen"]
tau_full = chosen["R-full"]["tau_c"]
tau_mat = chosen["R-mat"]["tau_c"]
sets = {k: [] for k in ("matter", "m3", "qual", "raw_q", "raw_q_plus", "abl_nomat", "abl_noI", "abl_noV6",
                        "abl_nocam", "abl_nounknown", "liq1", "mat4")}
ids = []
for v, d in data.items():
    ids.append(v)
    objs, stats, dur, counts = d["objs"], dict(d["stats"]), d["duration"], d.get("counts", {})
    ev, conf, chk, q1, _ = run_objects(objs, TH["mat"], cfg, "R-full")
    stats["q1_segments"] = float(q1)                      # Q1 count (needs θ, so computed here)
    sets["matter"].append(matter_features(objs, ev, conf, chk, dur, stats, tau_full))
    l1, m4 = material_presence(objs)
    sets["liq1"].append(l1)
    sets["mat4"].append(m4)
    sets["qual"].append(qual_features(objs, conf, stats, tau_full))
    sets["raw_q"].append(raw_q_features(objs, cfg, counts))
    sets["raw_q_plus"].append(raw_q_plus_features(objs, conf, dur, stats, cfg, tau_full, counts))
    e3, c3, k3, _, _ = run_objects(objs, TH["mat"], cfg, "R-mat")
    sets["m3"].append(matter_features(objs, e3, c3, k3, dur, stats, tau_mat))
    for name, key in (("abl-nomat", "abl_nomat"), ("abl-noI", "abl_noI"), ("abl-noV6", "abl_noV6"),
                      ("abl-nocam", "abl_nocam")):
        th = TH.get(FAMILY[name], TH["mat"])
        ea, ca, ka, _, _ = run_objects(objs, th, cfg, name)
        sets[key].append(matter_features(objs, ea, ca, ka, dur, stats, tau_full))
    # no Unknown handling: every window and event trusted, never-checkable patterns read as 0 instead of −1
    sets["abl_nounknown"].append(matter_features(objs, ev, conf, set(["V1", "V2", "V3", "V4", "V5", "V6"]), dur,
                                                 stats, 0.0))
arrays = {k: np.stack(x) for k, x in sets.items()}
if a.caption:
    from matter.perception.reid import ClipMaterial
    clip = ClipMaterial(cfg)
    cap = V.set_index("video_id").loc[ids, "caption"].fillna("").tolist()
    arrays["cap"] = np.concatenate([clip.text_embed(cap[i:i + 256]) for i in range(0, len(cap), 256)])
np.savez(wd(cfg, "features") / "rule_features.npz", ids=np.array(ids), **arrays)
print(f"features for {len(ids)} videos:", {k: v.shape for k, v in arrays.items()})
