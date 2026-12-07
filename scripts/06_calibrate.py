"""Calibrate θ, κ, δ_min, ε_M, slope thresholds and null Z distributions on CN-train (plan §4.3).

Threshold families:
  agn@α       area proxy, materials pooled (R-agn; α chosen later on validation from AGN_ALPHA_GRID)
  agn_strict  R-agn with a fixed low θ (α = 0.10; flags liquid / plume normal changes)
  agn_loose   R-agn with a fixed high θ (α = 0.001; misses rigid violations)
  pooled      material proxies, material keys pooled (R-mat-obs)
  mat         material proxies, material-specific keys (R-mat, R-full)
  pvb_cal     PVBench-style CV / count-jump limits on MATTER measurements (R-pvb-cal)
Also writes the per-combination source-scene count table (plan §5.6 step 1) and scene-bootstrap CIs.
--crossfit: if CN-train cannot reach the scene minimum, calibrate on train+val CN in two scene folds
(each val video is later scored with the fold that did not use it; recorded in calib/method.txt).
"""
import pickle
import pandas as pd
from _common import parser, setup, videos, load_all_series, wd
from matter.engine.calibrate import calibrate, count_table
from matter.engine.rules import AGN_ALPHA_GRID, AGN_FIXED_ALPHA, calibrate_pvb_cal

p = parser(__doc__)
p.add_argument("--bootstrap", type=int, default=1000)
p.add_argument("--crossfit", action="store_true")
p.add_argument("--secondary", action="store_true",
               help="G1 (12/07 §4): also a supplementary material θ on CN+HN train, same minimum rules "
                    "-> thresholds_mat_cnhn.pkl / .csv (main results keep CN-train)")
a, cfg = setup(p)
V = videos(cfg)
scene_of = dict(zip(V.video_id, V.scene))
out = wd(cfg, "calib")


def fit(cn_ids, tag=""):
    data = load_all_series(cfg, cn_ids)
    series = [o for d in data.values() for o in d["objs"]]
    print(f"[{tag or 'CN-train'}] {len(data)} videos, {len(series)} object series, "
          f"{len({scene_of[v] for v in data})} source scenes")
    fams = {f"agn@{al}": dict(proxy_override="area", pooled_material=True, alpha=al) for al in AGN_ALPHA_GRID}
    fams.update({k: dict(proxy_override="area", pooled_material=True, alpha=al) for k, al in AGN_FIXED_ALPHA.items()})
    fams.update(pooled=dict(proxy_override=None, pooled_material=True), mat=dict(proxy_override=None, pooled_material=False))
    for name, kw in fams.items():
        th = calibrate(series, scene_of, cfg, n_boot=a.bootstrap if name in ("mat", "pooled") else 0, **kw)
        pickle.dump(th, open(out / f"thresholds_{name}{tag}.pkl", "wb"))
        if name == "mat":
            rows = [dict(kind=k[0], key="|".join(map(str, k[1:])), scenes=n, windows=th.n_windows.get(k),
                         value=getattr(th, k[0]).get(k[1:]) if hasattr(th, k[0]) else None,
                         ci=th.ci.get(k)) for k, n in th.n_scenes.items()]
            pd.DataFrame(rows).to_csv(out / f"thresholds_mat{tag}.csv", index=False)
            weak = [k for k, v in th.delta_min.items() if (k[0], k[1]) in th.eps_m and v <= th.eps_m[(k[0], k[1])]]
            print("  mat: θ", {"|".join(map(str, k)): round(v, 4) for k, v in th.theta.items()})
            print("       κ", th.kappa, "| δ_min", th.delta_min, "| ε_M", th.eps_m)
            print("       null sizes", {"|".join(map(str, k)): len(v) for k, v in th.null.items()
                                       if k[2] in ("V1", "V2")})
            if weak:
                print("  V6 Unknown because δ_min <= ε_M for:", weak)
    from dataclasses import replace as _r
    nocam = [_r(o, q=o.alt["nocam"]) if "nocam" in o.alt else o for o in series]   # camera-correction ablation
    pickle.dump(calibrate(nocam, scene_of, cfg), open(out / f"thresholds_mat_nocam{tag}.pkl", "wb"))
    pickle.dump(calibrate_pvb_cal(data, cfg["engine"]["alpha"]), open(out / f"thresholds_pvb_cal{tag}.pkl", "wb"))
    pd.DataFrame(count_table(series, scene_of, cfg)).to_csv(out / f"sample_counts{tag}.csv", index=False)


cn_train = V[(V.subset == "CN") & (V.split == "train")].video_id
if not a.crossfit:
    fit(cn_train)
    (out / "method.txt").write_text("CN-train calibration\n")
else:
    import numpy as np
    cn = V[(V.subset == "CN") & V.split.isin(["train", "val"])]
    scenes = np.array(sorted(cn.scene.unique()))
    np.random.default_rng(0).shuffle(scenes)
    folds = [set(scenes[::2]), set(scenes[1::2])]
    for i, f in enumerate(folds):
        fit(cn[~cn.scene.isin(f)].video_id, tag=f"_fold{i}")
    pickle.dump({s: i for i, f in enumerate(folds) for s in f}, open(out / "crossfit_folds.pkl", "wb"))
    fit(cn_train)                     # train-only set still used for test scoring
    (out / "method.txt").write_text("cross-fitting over train+val CN (2 scene folds) for τ_video; CN-train for test\n")
if a.secondary:
    ids = V[V.subset.isin(["CN", "HN"]) & (V.split == "train")].video_id
    data2 = load_all_series(cfg, ids)
    ser2 = [o for d in data2.values() for o in d["objs"]]
    th2 = calibrate(ser2, scene_of, cfg, n_boot=0)
    pickle.dump(th2, open(out / "thresholds_mat_cnhn.pkl", "wb"))
    pd.DataFrame([dict(kind=k[0], key="|".join(map(str, k[1:])), scenes=n, windows=th2.n_windows.get(k),
                       value=getattr(th2, k[0]).get(k[1:]) if hasattr(th2, k[0]) else None)
                  for k, n in th2.n_scenes.items()]).to_csv(out / "thresholds_mat_cnhn.csv", index=False)
    print(f"[CN+HN-train secondary] {len(data2)} videos; θ",
          {"|".join(map(str, k)): round(v, 4) for k, v in th2.theta.items()})
print("sample-count table ->", out / "sample_counts.csv")
