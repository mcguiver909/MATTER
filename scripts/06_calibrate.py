"""Calibrate θ, κ, δ_min, ε_M, slope thresholds and null Z distributions on CN-train (plan §4.3).

Writes one threshold set per calibration family:
  agn    area proxy, materials pooled                      (R-agn)
  pooled material proxies, material keys pooled           (R-mat-obs)
  mat    material proxies, material-specific keys          (R-mat, R-full)
and prints how many source scenes back every key (keys below the minimum stay Unknown, never merged).
"""
import pickle
from _common import parser, setup, videos, load_all_series, work_dir
from matter.engine.calibrate import calibrate

a, cfg = setup(parser(__doc__))
V = videos(cfg)
cn = V[(V.subset == "CN") & (V.split == "train")]
data = load_all_series(cfg, cn.video_id)
series = [o for d in data.values() for o in d["objs"]]
scene_of = dict(zip(V.video_id, V.scene))
print(f"CN-train: {len(data)} videos with series, {len(series)} object series, "
      f"{cn[cn.video_id.isin(data)].scene.nunique()} source scenes")
fams = {"agn": dict(proxy_override="area", pooled_material=True),
        "pooled": dict(proxy_override=None, pooled_material=True),
        "mat": dict(proxy_override=None, pooled_material=False)}
for name, kw in fams.items():
    th = calibrate(series, scene_of, cfg, **kw)
    with open(work_dir(cfg, "calib") / f"thresholds_{name}.pkl", "wb") as f:
        pickle.dump(th, f)
    print(f"\n== {name} ==")
    for key, n in sorted(th.n_scenes.items(), key=str):
        print(f"  theta {key[1:]}: {n} scenes{'' if key[1:] in th.theta else '  -> Unknown (below minimum)'}")
    print("  kappa:", {k: round(v, 4) for k, v in th.kappa.items()})
    print("  delta_min:", {k: round(v, 4) for k, v in th.delta_min.items()})
    print("  eps_m:", {k: round(v, 4) for k, v in th.eps_m.items()})
    weak = [k for k, v in th.delta_min.items() if (k[0], k[1]) in th.eps_m and v <= th.eps_m[(k[0], k[1])]]
    if weak:
        print("  V6 Unknown because δ_min <= ε_M for:", weak)
