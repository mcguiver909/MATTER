"""Re-run measurement only (stage B) from kept raw perception output, e.g. while tuning on the pilot set."""
import pickle
from _common import parser, setup, videos, series_path, work_dir
from matter.pipeline import measure, save

a, cfg = setup(parser(__doc__))
V = videos(cfg).set_index("video_id")
n = 0
for f in sorted(work_dir(cfg, "raw").glob("*.pkl")):
    vid = f.stem
    with open(f, "rb") as fh:
        P = pickle.load(fh)
    save(measure(V.loc[vid], P, cfg), series_path(cfg, vid))
    n += 1
print(f"re-measured {n} videos")
