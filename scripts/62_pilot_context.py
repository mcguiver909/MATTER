"""Pilot step 3 (plan v3): candidates + context evidence for dev videos (train+val only; test refused).

  python scripts/62_pilot_context.py $S --split dev [--raw raw] [--limit N] [--subsets P,HN,CN]

Writes <work>/pilot/candidates_<split>.pkl (one row per candidate with FEATURES, label, cause, gt_idx, scene, model,
subset) and <work>/pilot/steps_<split>.npz (one-step table for the v2 model). Expert statements are used for labels
only (never as features). Runtime: CPU, roughly 0.3-1 s per video (estimate, unverified).
"""
from __future__ import annotations
import json
import time
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from _common import parser, setup, videos, smoke_subset, load_raw, pmap, EVAL_SUBSETS  # noqa: E402
from matter.config import work_dir  # noqa: E402
from matter.context import candidates_and_context, cause_label, match_gt, gt_all_patterns, step_table, FEATURES  # noqa: E402
from matter.eval.rave import load_synonyms, norm_noun  # noqa: E402


def one_video(vid: str, cfg: dict, raw: str):
    """(fps, candidate dicts, step table) of one video, or None if its raw cache is missing."""
    P = load_raw(cfg, raw, vid)
    return None if P is None else (float(P["fps"]), candidates_and_context(P, cfg), step_table(P, cfg))


def main():
    p = parser("pilot: candidates and context")
    p.add_argument("--split", default="dev", choices=["train", "val", "dev"])
    p.add_argument("--raw", default="raw")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--subsets", default=",".join(EVAL_SUBSETS))
    p.add_argument("--workers", type=int, default=1)
    a, cfg = setup(p)
    V = videos(cfg)
    splits = ["train", "val"] if a.split == "dev" else [a.split]
    V = V[V.split.isin(splits) & V.subset.isin(a.subsets.split(","))].copy()
    assert not (V.split == "test").any()
    V = smoke_subset(V, a.limit)                  # smoke test: subset x generator x scene (shared with 61)
    S = pd.read_pickle(Path(cfg["paths"]["work"]) / "statements_llm.pkl")
    gts = gt_all_patterns(S, V.video_id)
    syn = load_synonyms(Path("configs/rave_synonyms.yaml")) if Path("configs/rave_synonyms.yaml").exists() else {}
    rows, steps, missing, failed, t0 = [], [], [], [], time.time()
    recs = list(V.itertuples())
    for (i, r), (_, res, err) in zip(enumerate(recs), pmap(partial(one_video, cfg=cfg, raw=a.raw), [r.video_id for r in recs], a.workers)):
        if err:
            failed.append(r.video_id)
            print(f"FAILED {r.video_id}\n{err}", flush=True)
            continue
        if res is None:
            missing.append(r.video_id)
            continue
        fps, C, st = res
        g_ = gts.get(r.video_id, [])
        labs, gidx, nmatch = match_gt(C, g_, syn, return_idx=True)      # one representative per expert event (I-04)
        for c, lab, gi, nm in zip(C, labs, gidx, nmatch):
            c.update(video_id=r.video_id, scene=r.scene, split=r.split, subset=r.subset, model=getattr(r, "model", ""),
                     label=lab, cause=cause_label(c) if lab == "normal" else "",
                     prompt_norm=norm_noun(c["prompt"]), prompt_group=syn.get(norm_noun(c["prompt"]), norm_noun(c["prompt"])),
                     t_native=c["t"] * fps, n_gt=len(g_), gt_idx=gi, gt_n_match=nm)
            rows.append(c)
        if len(st):
            steps.append(np.column_stack([np.full(len(st), i), st]))
    df = pd.DataFrame(rows)
    out = work_dir(cfg, "pilot")
    df.to_pickle(out / f"candidates_{a.split}.pkl")
    np.savez(out / f"steps_{a.split}.npz", steps=np.concatenate(steps) if steps else np.zeros((0, 5 + 8)),
             video_ids=V.video_id.to_numpy())
    import resource
    el = time.time() - t0
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    n_ok = max(len(V) - len(missing) - len(failed), 1)
    (out / f"timing_{a.split}.json").write_text(json.dumps(dict(videos=len(V), raw_missing=missing, failed=failed, workers=a.workers, seconds=el,
                                                                sec_per_video=el / n_ok, peak_rss_mb=rss)))
    print(f"videos {len(V)} (raw missing {len(missing)}, failed {len(failed)}); candidates {len(df)}; {el:.0f}s ({el / n_ok:.2f} s/video), peak RSS {rss:.0f} MB; by kind:\n{df.kind.value_counts().to_string()}")
    print(f"labels:\n{df.label.value_counts().to_string()}\ncauses (normal):\n{df[df.label == 'normal'].cause.value_counts().to_string()}")
    print("wrote", out / f"candidates_{a.split}.pkl")


if __name__ == "__main__":
    main()
