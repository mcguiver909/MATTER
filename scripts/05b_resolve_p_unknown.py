"""P-미상 (conservation statement without a material word) -> P or P-밖 from the materials seen in the video
(caption lexicon + CLIP on tracked objects), never from detector outputs (plan §3). Updates work/videos.pkl
and prints the resulting P / P_out / unresolved counts. Run after extraction, before calibration."""
import pandas as pd
from _common import parser, setup, work_dir, load_all_series
from matter.data.labels import reassign_p_unknown

a, cfg = setup(parser(__doc__))
f = work_dir(cfg) / "videos.pkl"
V = pd.read_pickle(f)
unk = V[V.subset == "P_unk"]
data = load_all_series(cfg, unk.video_id)
mats = {v: {o.material.replace("liquid_surface", "liquid") for o in d["objs"]} for v, d in data.items()}
V2 = reassign_p_unknown(V, mats)
V2.to_pickle(f)
print("P_unk before:", len(unk), "| after:", V2.subset.value_counts().reindex(["P", "P_unk", "P_out"]).to_dict(),
      "| resolved from video:", int((V2.get("label_source") == "video_material").sum()))
