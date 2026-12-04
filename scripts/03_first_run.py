"""First run on one video: per-model wall time and peak GPU memory (plan §5.6 step 0)."""
import json
import time
import pandas as pd
from _common import parser, setup, work_dir
from matter.pipeline import Models, perceive, measure

p = parser(__doc__)
p.add_argument("--video", required=True, help="video_id or file stem")
a, cfg = setup(p)
import torch  # noqa: E402
idx = pd.read_pickle(work_dir(cfg) / "index.pkl")
row = idx[(idx.video_id == a.video) | (idx.filename == a.video.replace(".mp4", ""))].iloc[0]
M = Models(cfg)
report = {}
for name in ("sam", "moge", "raft"):
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    getattr(M, name)
    report[f"load_{name}_s"] = round(time.time() - t0, 1)
torch.cuda.reset_peak_memory_stats()
P = perceive(row, M, cfg)
report.update({f"{k}_s": round(v, 1) for k, v in P["timing"].items()})
report["peak_gpu_GB"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
t0 = time.time()
out = measure(row, P, cfg)
report["measure_s"] = round(time.time() - t0, 1)
report["objects"] = [(o.obj, o.material) for o in out["objs"]]
report["relations"] = out["relations"]
report["stats"] = out["stats"]
print(json.dumps(report, indent=2, ensure_ascii=False, default=float))
