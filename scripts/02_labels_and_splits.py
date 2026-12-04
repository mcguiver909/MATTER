"""Statement-level rule labels -> video subsets (P, P_out, HN, CN, U), optional human review, scene split."""
import pandas as pd
from _common import parser, setup, work_dir, dev_filenames
from matter.data.labels import rule_labels, apply_review
from matter.data.splits import scene_split, check_split

a, cfg = setup(parser(__doc__))
idx = pd.read_pickle(work_dir(cfg) / "index.pkl")
S, V = rule_labels(idx)
if cfg["paths"].get("review_csv"):
    V = apply_review(V, pd.read_csv(cfg["paths"]["review_csv"]))
V = V.merge(idx[["video_id", "video_path", "caption"]], on="video_id", how="left")
V["subset"] = V.get("final_subset", V["subset_rule"]).fillna(V["subset_rule"])
sp = scene_split(V, tuple(cfg["data"]["split_ratio"]), cfg["data"]["seed"], dev_filenames(cfg))
c = check_split(sp)
assert c["scene_leaks"] == 0 and c["dev_videos_in_test"] == 0, c
sp.to_pickle(work_dir(cfg) / "videos.pkl")
S.to_pickle(work_dir(cfg) / "statements.pkl")
print(pd.crosstab(sp["subset"], sp["split"], margins=True))
print(c)
