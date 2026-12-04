"""Perception + measurement for every video in range (shardable over GPUs), one pickle per video.

  CUDA_VISIBLE_DEVICES=0 python scripts/04_extract.py --shard 0 --nshards 4 &
  CUDA_VISIBLE_DEVICES=1 python scripts/04_extract.py --shard 1 --nshards 4 &  ...

Raw point maps / flows are kept only for the keep list (pilot + measurement-validation videos, plan §5.6).
"""
import pickle
import traceback
from pathlib import Path
from _common import parser, setup, videos, series_path, work_dir, dev_filenames
from matter.pipeline import Models, perceive, measure, save

p = parser(__doc__)
p.add_argument("--shard", type=int, default=0)
p.add_argument("--nshards", type=int, default=1)
p.add_argument("--subsets", default="P,P_out,HN,CN", help="processing range (plan §3)")
p.add_argument("--only", default=None, help="text file of video ids / stems to process (e.g. configs/pilot16.txt)")
p.add_argument("--keep-raw", default=None, help="text file of stems whose raw perception output is kept")
a, cfg = setup(p)
V = videos(cfg)
V = V[V["subset"].isin(a.subsets.split(",")) & (V["video_path"].fillna("") != "")]
if a.only:
    names = {l.strip().replace(".mp4", "") for l in Path(a.only).read_text().splitlines() if l.strip()}
    V = V[V["video_id"].isin(names) | V["filename"].isin(names)]
keep = dev_filenames(cfg) | ({l.strip() for l in Path(a.keep_raw).read_text().splitlines()} if a.keep_raw else set())
V = V.sort_values("video_id").iloc[a.shard::a.nshards]
M = Models(cfg)
done = fail = 0
for _, row in V.iterrows():
    out = series_path(cfg, row["video_id"])
    if out.exists():
        continue
    try:
        P = perceive(row, M, cfg)
        res = measure(row, P, cfg)
        save(res, out)
        if row["filename"] in keep:
            with open(work_dir(cfg, "raw") / f"{row['video_id']}.pkl", "wb") as f:
                pickle.dump(P, f)
        done += 1
    except Exception:  # noqa: BLE001
        fail += 1
        with open(work_dir(cfg, "logs") / f"extract_fail_{a.shard}.txt", "a") as f:
            f.write(f"{row['video_id']}\n{traceback.format_exc()}\n")
    if (done + fail) % 25 == 0:
        print(f"shard {a.shard}: {done} done, {fail} failed / {len(V)}", flush=True)
print(f"shard {a.shard}: finished, {done} done, {fail} failed")
