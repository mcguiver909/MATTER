"""Statement labels (LLM extraction if work/statements_llm.pkl exists, else keyword rules) -> video subsets
(P, P_unk, P_out, HN, CN, U; capped by data.subset_max per scene -> <subset>_rest), optional human overrides,
source-scene split (70/10/20, stratified), pilot / dev scenes forced to train+val."""
import pandas as pd
from _common import parser, setup, work_dir, dev_filenames, bad_videos
from matter.data.labels import rule_labels, apply_review, video_subsets
from matter.data.llm_labels import to_statement_table
from matter.data.splits import scene_split, check_split, cap_subsets

a, cfg = setup(parser(__doc__))
idx = pd.read_pickle(work_dir(cfg) / "index.pkl")
S, V = rule_labels(idx)
llm_f = work_dir(cfg) / "statements_llm.pkl"
if llm_f.exists():                      # final labels from the LLM extraction (v3.14); rule labels kept alongside
    S_llm = pd.read_pickle(llm_f)
    V = V.merge(video_subsets(idx, to_statement_table(S_llm), suffix="llm").drop(
        columns=["filename", "scene", "model", "view", "has_glitches", "glitch_category", "severity"]), on="video_id")
    S = S_llm
    print("label source: LLM extraction (statements_llm.pkl); rule vs LLM subset agreement:",
          round(float((V.subset_rule == V.subset_llm).mean()), 3))
else:
    print("label source: keyword rules (run 02b_llm_statement_labels.py for the LLM extraction)")
V = apply_review(V, pd.read_csv(cfg["paths"]["review_csv"]) if cfg["paths"].get("review_csv") else None)
V = V.merge(idx[["video_id", "video_path", "caption"]], on="video_id", how="left")
sp = scene_split(V, tuple(cfg["data"]["split_ratio"]), cfg["data"]["seed"], dev_filenames(cfg))
c = check_split(sp)
assert c["scene_leaks"] == 0 and c["dev_videos_in_test"] == 0, c
caps = cfg["data"].get("subset_max")
if caps:                                # v3.15 time budget: subsets sampled by source scene, rest = <subset>_rest
    before = sp.subset.value_counts()
    sp = cap_subsets(sp, caps, cfg["data"]["seed"], dev_filenames(cfg))
    after = sp.subset.value_counts()
    print("subset caps (data.subset_max):", {k: f"{int(before.get(k, 0))} -> {int(after.get(k, 0))}" for k in caps})
sp.to_pickle(work_dir(cfg) / "videos.pkl")
S.to_pickle(work_dir(cfg) / "statements.pkl")
print(pd.crosstab(sp["subset"], sp["split"], margins=True))
print(c, "| excluded corrupted files:", sorted(bad_videos()))
