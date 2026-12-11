"""Perception + measurement for every video in the processing range (shardable over GPUs), one pickle per video.

  CUDA_VISIBLE_DEVICES=0 python scripts/04_extract.py --shard 0 --nshards 4 &   (one per GPU)

Processing range (plan §3): P + P_unk + CN + HN (U and P_out excluded). The first full run records the
extraction settings (plan §3 '설정 동결'); later runs refuse changed settings unless --allow-change --note.
Raw perception outputs are kept only for the keep list (pilot + measurement-validation videos, plan §4.4).
"""
import pickle
import traceback
from pathlib import Path
from _common import parser, setup, videos, series_path, work_dir, dev_filenames, freeze_check
from matter.pipeline import save_raw, Models, perceive, measure, save

p = parser(__doc__)
p.add_argument("--shard", type=int, default=0)
p.add_argument("--nshards", type=int, default=1)
p.add_argument("--subsets", default="P,P_unk,HN,CN")
p.add_argument("--only", default=None, help="text file of stems (e.g. configs/pilot16.txt); skips the freeze check")
p.add_argument("--keep-raw", default=None, help="'all', or a text file of stems whose raw perception output is kept (gzip)")
p.add_argument("--allow-change", action="store_true")
p.add_argument("--note", default="")
p.add_argument("--extra-prompts", default=None,
               help="12/11 (prereg §22): comma list of generic prompts to ADD to existing raw perception (SAM only; "
                    "MoGe / RAFT reused). Reads work/<--merge-raw>/<id>.pkl.gz, writes work/<--raw-out>/<id>.pkl.gz. "
                    "No series is written (run 05 with --raw <raw-out> afterwards).")
p.add_argument("--merge-raw", default="raw")
p.add_argument("--raw-out", default="raw_x")
a, cfg = setup(p)
V = videos(cfg)
V = V[V["subset"].isin(a.subsets.split(",")) & (V["video_path"].fillna("") != "")]
if a.only:
    names = {l.strip().replace(".mp4", "") for l in Path(a.only).read_text().splitlines() if l.strip()}
    V = V[V["video_id"].isin(names) | V["filename"].isin(names)]
else:
    print("frozen settings:", freeze_check(cfg, a.allow_change, a.note))
keep_all = a.keep_raw == "all"
keep = dev_filenames(cfg) | ({l.strip() for l in Path(a.keep_raw).read_text().splitlines()}
                             if a.keep_raw and not keep_all else set())
V = V.sort_values("video_id").iloc[a.shard::a.nshards]
M = Models(cfg)
done = fail = 0
if a.extra_prompts:                      # extra-prompt pass over existing raw (prereg §22)
    from matter.pipeline import load, perceive_extra
    extra = [q.strip() for q in a.extra_prompts.split(",") if q.strip()]
    src, dst = work_dir(cfg, a.merge_raw), work_dir(cfg, a.raw_out)
    for _, row in V.iterrows():
        f_in, f_out = src / f"{row['video_id']}.pkl.gz", dst / f"{row['video_id']}.pkl.gz"
        if f_out.exists() or not f_in.exists():
            continue
        try:
            save_raw(perceive_extra(row, load(f_in), M, cfg, extra), dst / f"{row['video_id']}.pkl")
            done += 1
        except Exception:  # noqa: BLE001
            fail += 1
            with open(work_dir(cfg, "logs") / f"extract_extra_fail_{a.shard}.txt", "a") as f:
                f.write(f"{row['video_id']}\n{traceback.format_exc()}\n")
        if (done + fail) % 25 == 0:
            print(f"shard {a.shard}: {done} done, {fail} failed / {len(V)} (extra prompts {extra})", flush=True)
    print(f"shard {a.shard}: finished, {done} done, {fail} failed (extra prompts)")
    raise SystemExit(0)
for _, row in V.iterrows():
    out = series_path(cfg, row["video_id"])
    if out.exists():
        continue
    try:
        P = perceive(row, M, cfg)
        save(measure(row, P, cfg), out)
        if keep_all or row["filename"] in keep:
            save_raw(P, work_dir(cfg, "raw") / f"{row['video_id']}.pkl")
        done += 1
    except Exception:  # noqa: BLE001
        fail += 1
        with open(work_dir(cfg, "logs") / f"extract_fail_{a.shard}.txt", "a") as f:
            f.write(f"{row['video_id']}\n{traceback.format_exc()}\n")
    if (done + fail) % 25 == 0:
        print(f"shard {a.shard}: {done} done, {fail} failed / {len(V)}", flush=True)
print(f"shard {a.shard}: finished, {done} done, {fail} failed")
