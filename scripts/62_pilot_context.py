"""Pilot step 3 (plan v3): candidates + context evidence for dev videos (train+val only; test refused).

  python scripts/62_pilot_context.py $S --split dev [--raw raw] [--limit N] [--subsets P,HN,CN]

Writes <work>/pilot/candidates_<split>.pkl (one row per candidate with FEATURES, label, cause, gt_idx, scene, model,
subset) and <work>/pilot/steps_<split>.npz (one-step table for the v2 model). Expert statements are used for labels
only (never as features). Runtime: CPU, roughly 0.3-1 s per video (estimate, unverified).
"""
from __future__ import annotations
import gzip
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from _common import parser, setup, videos, EVAL_SUBSETS  # noqa: E402
from matter.config import work_dir  # noqa: E402
from matter.context import candidates_and_context, cause_label, match_gt, gt_all_patterns, step_table, FEATURES  # noqa: E402
from matter.eval.rave import load_synonyms, norm_noun  # noqa: E402


def main():
    p = parser("pilot: candidates and context")
    p.add_argument("--split", default="dev", choices=["train", "val", "dev"])
    p.add_argument("--raw", default="raw")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--subsets", default=",".join(EVAL_SUBSETS))
    a, cfg = setup(p)
    V = videos(cfg)
    splits = ["train", "val"] if a.split == "dev" else [a.split]
    V = V[V.split.isin(splits) & V.subset.isin(a.subsets.split(","))].copy()
    assert not (V.split == "test").any()
    if a.limit:                                   # smoke test: spread over subset x generator x scene
        V = V.sample(frac=1, random_state=0).sort_values(["subset", "model", "scene"])
        V = pd.concat([g.drop_duplicates("scene").head(max(1, a.limit // 3)) for _, g in V.groupby("subset")])
    S = pd.read_pickle(Path(cfg["paths"]["work"]) / "statements_llm.pkl")
    gts = gt_all_patterns(S, V.video_id)
    syn = load_synonyms(Path("configs/rave_synonyms.yaml")) if Path("configs/rave_synonyms.yaml").exists() else {}
    raw_dir = work_dir(cfg, a.raw)
    rows, steps, missing, t0 = [], [], 0, time.time()
    for i, r in enumerate(V.itertuples()):
        f = raw_dir / f"{r.video_id}.pkl.gz"
        if not f.exists():
            missing += 1
            continue
        with gzip.open(f, "rb") as g:
            P = pickle.load(g)
        C = candidates_and_context(P, cfg)
        g_ = gts.get(r.video_id, [])
        labs = match_gt(C, g_, syn)
        for c, lab in zip(C, labs):
            c.update(video_id=r.video_id, scene=r.scene, split=r.split, subset=r.subset, model=getattr(r, "model", ""),
                     label=lab, cause=cause_label(c) if lab == "normal" else "",
                     prompt_norm=norm_noun(c["prompt"]), prompt_group=syn.get(norm_noun(c["prompt"]), norm_noun(c["prompt"])),
                     t_native=c["t"] * P["fps"], n_gt=len(g_))
            # which GT event (first match) for joint AP bookkeeping
            c["gt_idx"] = -1
            if lab == "violation":
                for gi, (t0_, t1_, pats, nouns) in enumerate(g_):
                    if (t0_ - 0.5) <= c["t_c"] <= (t1_ + 0.5) or (t0_ - 0.5) <= c["t_v"] <= (t1_ + 0.5):
                        c["gt_idx"] = gi
                        break
            rows.append(c)
        st = step_table(P, cfg)
        if len(st):
            steps.append(np.column_stack([np.full(len(st), i), st]))
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(V)} videos, {len(rows)} candidates, {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    out = work_dir(cfg, "pilot")
    df.to_pickle(out / f"candidates_{a.split}.pkl")
    np.savez(out / f"steps_{a.split}.npz", steps=np.concatenate(steps) if steps else np.zeros((0, 5 + 8)),
             video_ids=V.video_id.to_numpy())
    import resource
    el = time.time() - t0
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    (out / f"timing_{a.split}.json").write_text(json.dumps(dict(videos=len(V), seconds=el, sec_per_video=el / max(len(V) - missing, 1), peak_rss_mb=rss)))
    print(f"videos {len(V)} (raw missing {missing}); candidates {len(df)}; {el:.0f}s ({el / max(len(V) - missing, 1):.2f} s/video), peak RSS {rss:.0f} MB; by kind:\n{df.kind.value_counts().to_string()}")
    print(f"labels:\n{df.label.value_counts().to_string()}\ncauses (normal):\n{df[df.label == 'normal'].cause.value_counts().to_string()}")
    print("wrote", out / f"candidates_{a.split}.pkl")


if __name__ == "__main__":
    main()
