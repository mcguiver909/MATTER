"""Re-run measurement only (stage B) from kept raw perception output — pilot tuning, the camera-correction
ablation (--set measure.camera_correction=false --out series_nocam) and measurement validation."""
import pickle
from _common import parser, setup, videos, work_dir
from matter.pipeline import measure, save

p = parser(__doc__)
p.add_argument("--out", default="series", help="output folder under work/ (default overwrites work/series)")
a, cfg = setup(p)
V = videos(cfg).set_index("video_id")
n = 0
for f in sorted(work_dir(cfg, "raw").glob("*.pkl")):
    vid = f.stem
    if vid not in V.index:
        continue
    with open(f, "rb") as fh:
        P = pickle.load(fh)
    save(measure(V.loc[vid], P, cfg), work_dir(cfg, a.out) / f"{vid}.pkl")
    n += 1
print(f"re-measured {n} videos -> work/{a.out}")
