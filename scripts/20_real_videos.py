"""Real footage checks with frozen settings (plan §3, §4.2, §5.5; optional):
  * false-alarm rate on real videos (e.g. Physics-IQ): share of videos with a trusted R-full event at τ_video
  * κ on real footage: share of observed change rates inside interaction intervals that fall within κ
  * rigid size stability under camera motion: median and 95th percentile of |a_t − 1| for rigid objects
Input: a folder of mp4 files and a CSV with columns filename, caption (Physics-IQ provides scene descriptions).
"""
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from _common import parser, setup, wd
from matter.pipeline import Models, perceive, measure
from matter.engine.core import video_score, norm_delta
from matter.engine.rules import run_objects

p = parser(__doc__)
p.add_argument("folder")
p.add_argument("--captions", required=True)
a, cfg = setup(p)
th = pickle.load(open(wd(cfg, "calib") / "thresholds_mat.pkl", "rb"))
ch = pickle.load(open(wd(cfg, "results") / "rule_events.pkl", "rb"))["chosen"]["R-full"]
C = pd.read_csv(a.captions)
M = Models(cfg)
rows, rates, sizes = [], [], []
for r in C.itertuples():
    f = Path(a.folder) / (r.filename if str(r.filename).endswith(".mp4") else f"{r.filename}.mp4")
    if not f.exists():
        continue
    row = dict(video_id=f.stem, video_path=str(f), caption=r.caption)
    out = measure(row, perceive(row, M, cfg), cfg)
    evs, conf, _, _, _ = run_objects(out["objs"], th, cfg, "R-full")
    s, cov = video_score(evs, conf, ch["tau_c"])
    rows.append(dict(filename=f.name, score=s, alarm=bool(np.isfinite(s) and s >= ch["tau_video"]), **cov))
    for o in out["objs"]:
        if o.material == "rigid":
            a_t = np.cbrt(o.q[np.isfinite(o.q)])
            sizes += list(np.abs(a_t - 1))
        for rel in o.rels:
            k = th.kappa.get((th.key_mat(o.material), o.proxy, rel.kind))
            D = rel.t_e - rel.t_s
            d = norm_delta(o, rel.t_s, rel.t_e, max(D, 1e-3), None, o.proxy)
            if k is not None and np.isfinite(d) and D > 0:
                rates.append(abs(d) / D <= k)
df = pd.DataFrame(rows)
df.to_csv(wd(cfg, "results") / "real_videos.csv", index=False)
print(dict(videos=len(df), false_alarm_rate=float(df.alarm.mean()) if len(df) else None,
           video_coverage=float(np.isfinite(df.score).mean()) if len(df) else None,
           kappa_within=float(np.mean(rates)) if rates else None, kappa_n=len(rates),
           rigid_abs_a_minus_1_median=float(np.median(sizes)) if sizes else None,
           rigid_abs_a_minus_1_p95=float(np.quantile(sizes, .95)) if sizes else None))
