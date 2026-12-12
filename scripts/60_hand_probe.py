"""Pilot pre-check: why are the hand/relational context features all ~0?  (CPU, seconds)

  python scripts/60_hand_probe.py $S paths.work=./work_v1b --raw raw --split dev --limit 60

Prints, over the same smoke subset as 61/62:
  - mask shapes per prompt (a hand mask at another resolution than the object masks makes every overlap 0)
  - per video: hand tracks, frames with a hand mask, judged D candidates, and for each D the hand cover at e-1
  - a frame-key sample of the hand masks (are masks stored at every native frame or only some?)
"""
from __future__ import annotations
import gzip
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
from _common import parser, setup, videos, smoke_subset, EVAL_SUBSETS  # noqa: E402
from matter.context import HAND, judged, _iou_cover, _union_at  # noqa: E402
from matter.measure.existence import present_runs  # noqa: E402
from matter.config import work_dir  # noqa: E402


def main():
    p = parser("hand / relational feature probe")
    p.add_argument("--raw", default="raw")
    p.add_argument("--split", default="dev")
    p.add_argument("--limit", type=int, default=60)
    a, cfg = setup(p)
    V = videos(cfg)
    splits = ["train", "val"] if a.split == "dev" else [a.split]
    V = smoke_subset(V[V.split.isin(splits) & V.subset.isin(EVAL_SUBSETS)], a.limit)
    raw_dir = work_dir(cfg, a.raw)
    a_min = cfg["measure"].get("min_object_area", 0.001)
    shapes = Counter()
    prompts = Counter()
    n_hand_vid, n_D, n_D_hand_cov = 0, 0, 0
    covs = []
    for r in V.itertuples():
        f = raw_dir / f"{r.video_id}.pkl.gz"
        if not f.exists():
            continue
        with gzip.open(f, "rb") as fh:
            P = pickle.load(fh)
        tracks, T = P["tracks"], int(P["n_native"])
        for tr in tracks:
            prompts[tr["prompt"]] += 1
            for m in list(tr["masks"].values())[:1]:
                shapes[(tr["prompt"] in HAND, tuple(m.shape))] += 1
        hand_idx = [j for j, tr in enumerate(tracks) if tr["prompt"] in HAND]
        shape = next((m.shape for tr in tracks for m in tr["masks"].values()), None)
        if hand_idx:
            n_hand_vid += 1
            keys = sorted(tracks[hand_idx[0]]["masks"].keys())
            hand_frames = sum(len(tracks[j]["masks"]) for j in hand_idx)
            print(f"{r.video_id} {r.subset}: hands {len(hand_idx)}, hand mask frames {hand_frames}/{T}, "
                  f"key sample {keys[:5]}..{keys[-3:]}, hand mask shape {next(iter(tracks[hand_idx[0]]['masks'].values())).shape}, obj shape {shape}")
        for k, tr in enumerate(tracks):
            if not judged(tr):
                continue
            for s, e in present_runs(tr["area"] >= a_min):
                if e < T:
                    n_D += 1
                    loc = tr["masks"].get(e - 1)
                    c = _iou_cover(loc, _union_at(tracks, hand_idx, e - 1, shape)) if hand_idx else -1.0
                    if hand_idx:
                        covs.append(c)
                        n_D_hand_cov += c > 0.05
                    if loc is None:
                        print(f"  !! {r.video_id} track {tr['prompt']} run end {e}: no mask at e-1 (area={tr['area'][e-1]:.4f})")
    print("\nprompts:", dict(prompts))
    print("mask shapes (is_hand, shape):", dict(shapes))
    print(f"videos with a hand track: {n_hand_vid}/{len(V)}; D run-ends {n_D}; with hand cover>0.05 at e-1: {n_D_hand_cov}")
    if covs:
        print("hand cover at e-1 quantiles:", np.round(np.quantile(covs, [0.5, 0.75, 0.9, 0.95, 1.0]), 3))


if __name__ == "__main__":
    main()
