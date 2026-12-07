"""P-미상 (conservation statement without a material word) -> P or P-밖 from the materials seen in the video
(series materials: lexicon + reviewed noun table since 12/07), never from detector outputs (plan §3). Updates work/videos.pkl
and prints the resulting P / P_out / unresolved counts. Run after extraction, before calibration."""
import pandas as pd
from _common import parser, setup, work_dir, load_all_series
from matter.data.labels import reassign_p_unknown

p = parser(__doc__)
p.add_argument("--redo", action="store_true", help="after a re-measurement (e.g. new materials, 12/07 M1): put "
               "videos resolved from the video back to P_unk first, then resolve again")
a, cfg = setup(p)
f = work_dir(cfg) / "videos.pkl"
V = pd.read_pickle(f)
if a.redo and "label_source" in V:
    back = V.label_source == "video_material"
    V.loc[back, "subset"] = "P_unk"
    V.loc[back, "label_source"] = "llm" if "subset_llm" in V else "rule"
    print("redo: put back to P_unk:", int(back.sum()))
unk = V[V.subset == "P_unk"]
data = load_all_series(cfg, unk.video_id)
mats = {v: {o.material.replace("liquid_surface", "liquid") for o in d["objs"]} for v, d in data.items()}
V2 = reassign_p_unknown(V, mats)
V2.to_pickle(f)
print("P_unk before:", len(unk), "| after:", V2.subset.value_counts().reindex(["P", "P_unk", "P_out"]).to_dict(),
      "| resolved from video:", int((V2.get("label_source") == "video_material").sum()))
