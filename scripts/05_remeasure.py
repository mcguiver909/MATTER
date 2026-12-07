"""Re-run measurement only (stage B) from kept raw perception output — the measurement fixes of
docs/MEASURE_FIX_PLAN.md, pilot tuning, the camera-correction ablation (--set measure.camera_correction=false
--out series_nocam) and measurement validation. CPU only: can run while the GPUs do something else.

  python scripts/05_remeasure.py $S --raw raw_pilot_v1 --out series_pilot_v2 --workers 8      # pilot 16
  python scripts/05_remeasure.py $S --out series_v2 --workers 16 --note "F1-F7 measurement fixes"  # all
"""
import os
import sys
if "--workers" in sys.argv:                      # one BLAS / OpenCV thread per worker process
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "1")
import hashlib
import json
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from _common import parser, setup, videos, work_dir

p = parser(__doc__)
p.add_argument("--raw", default="raw", help="folder of raw perception output under work/ (default work/raw)")
p.add_argument("--out", default="series", help="output folder under work/ (default overwrites work/series)")
p.add_argument("--workers", type=int, default=1, help="parallel processes (video level)")
p.add_argument("--limit", type=int, default=0, help="first N videos only (timing check)")
p.add_argument("--skip-existing", action="store_true", help="keep outputs that already exist (resume)")
p.add_argument("--note", default="", help="reason recorded in work/freeze_log.jsonl")
p.add_argument("--ids", default=None, help="only these videos: CSV with a video_id column (e.g. windows_key.csv)")
a, cfg = setup(p)


def _one(vid, row, path, out):
    import cv2
    cv2.setNumThreads(1)
    from matter.pipeline import measure, save, load
    t0 = time.time()
    try:
        save(measure(row, load(path), cfg), out)
        return vid, time.time() - t0, None
    except Exception:  # noqa: BLE001
        return vid, time.time() - t0, traceback.format_exc()


if __name__ == "__main__":
    V = videos(cfg).set_index("video_id")
    raw_dir, out_dir = work_dir(cfg, a.raw), work_dir(cfg, a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(list(raw_dir.glob("*.pkl")) + list(raw_dir.glob("*.pkl.gz")))
    only = None
    if a.ids:
        import pandas as pd
        only = set(pd.read_csv(a.ids).video_id.astype(str))
    jobs = []
    for f in files:
        vid = f.name.split(".pkl")[0]
        if vid not in V.index or (only is not None and vid not in only):
            continue
        out = out_dir / f"{vid}.pkl"
        if a.skip_existing and out.exists():
            continue
        jobs.append((vid, V.loc[vid].to_dict() | {"video_id": vid}, f, out))
    if a.limit:
        jobs = jobs[:a.limit]
    # record which measurement / interaction settings produced this folder (extraction freeze is unchanged)
    snap = {k: cfg[k] for k in ("measure", "interaction")}
    h = hashlib.sha1(json.dumps(snap, sort_keys=True, default=str).encode()).hexdigest()[:12]
    with open(work_dir(cfg) / "freeze_log.jsonl", "a") as fh:
        fh.write(json.dumps(dict(event="remeasure", raw=a.raw, out=a.out, measure_hash=h, n=len(jobs),
                                 note=a.note, time=time.strftime("%Y-%m-%d %H:%M:%S"))) + "\n")
    print(f"{len(jobs)} videos  {raw_dir} -> {out_dir}  workers={a.workers}  measure settings {h}", flush=True)

    fails, secs, t0 = [], [], time.time()
    if a.workers <= 1:
        it = (_one(*j) for j in jobs)
    else:
        ex = ProcessPoolExecutor(a.workers)
        it = as_completed([ex.submit(_one, *j) for j in jobs])
    for i, r in enumerate(it, 1):
        vid, dt, err = r.result() if hasattr(r, "result") else r
        secs.append(dt)
        if err:
            fails.append(vid)
            (out_dir / f"{vid}.remeasure_fail.txt").write_text(err)
        if i % 50 == 0 or i == len(jobs):
            el = time.time() - t0
            print(f"  {i}/{len(jobs)}  {el / 60:.1f} min  mean {sum(secs) / len(secs):.1f} s/video  "
                  f"eta {el / i * (len(jobs) - i) / 60:.0f} min  fails {len(fails)}", flush=True)
    print(f"re-measured {len(jobs) - len(fails)} videos -> work/{a.out}  ({len(fails)} failed"
          + (f", see {a.out}/*.remeasure_fail.txt" if fails else "") + ")")
