"""Sensitivity of R-full (plan §5.3).
  registered (default since 12/07, pre-registration §8 M09): minimum scenes for θ 10 / 50 (main 20) and
                     α 0.005 / 0.05 (main 0.01) only
  --adjacent / --full: the older two stages below (not run for the course report)
  stage 1 (default): adjacent values only — W_s 0.25 / 0.75 s, W_g 1 / 2 s, V6 duration 1.5 / 3 s,
                     α 0.005 / 0.05 — does the main result flip?
  stage 2 (--full):  W_s ∈ {0.25, 0.5, 0.75, 1.0}, W_g ∈ {1, 1.5, 2, 3}, V6 ∈ {1.5, 2, 3}, α ∈ {0.005, 0.01, 0.05},
                     video-level FPR target ∈ {5, 10, 20}%, min object area ∈ {0.05, 0.1, 0.5}% (objects whose peak
                     area is below are dropped), SAM confidence floor τ_conf ∈ {0.1, 0.3, 0.5} (samples with
                     c_trk below are treated as absent)
For each setting: recalibrate on CN-train, choose τ_C on val, report E3 AUROC (Unknown = 0), video coverage and
the operating point on test. Reporting only — the main settings are not re-chosen from these numbers."""
import copy
import pickle
from dataclasses import replace
import numpy as np
import pandas as pd
from _common import parser, setup, videos, load_all_series, wd, EVAL_SUBSETS
from matter.engine.calibrate import calibrate
from matter.engine.rules import run_variant
from matter.eval.metrics import auroc, unknown_as_zero, threshold_at_fpr, operating_point

p = parser(__doc__)
p.add_argument("--full", action="store_true")
p.add_argument("--adjacent", action="store_true", help="older stage 1 grid (windows, V6, α)")
a, cfg0 = setup(p)
V = videos(cfg0)
V = V[V.subset.isin(EVAL_SUBSETS)]
data = load_all_series(cfg0, V.video_id, min_area=0.0)      # raw (>= 0.05%); filtered per setting below
V = V[V.video_id.isin(data)]
scene_of = dict(zip(V.video_id, V.scene))
split = {s: V[V.split == s] for s in ("train", "val", "test")}
cn_train = split["train"][split["train"].subset == "CN"].video_id


def objs_with(min_area=0.001, conf_floor=None):
    from matter.engine.series import apply_min_area
    out = {}
    for v, d in data.items():
        os_ = []
        for o in apply_min_area(d["objs"], min_area):
            if conf_floor is not None:
                low = o.c_trk < conf_floor
                o = replace(o, present=o.present & ~low, q=np.where(low, np.nan, o.q).astype(np.float32))
            os_.append(o)
        out[v] = os_
    return out


def run(label, cfg, objs, target_fpr=0.10):
    th = calibrate([o for v in cn_train for o in objs[v]], scene_of, cfg)
    va, te = split["val"], split["test"]
    yv, yt = (va.subset == "P").astype(int).to_numpy(), (te.subset == "P").astype(int).to_numpy()
    best = None
    for tc in cfg["engine"]["tau_c_candidates"]:
        r = run_variant("R-full", {v: objs[v] for v in va.video_id}, th, cfg, tc)
        auc = auroc(yv, unknown_as_zero([r[v]["score"] for v in va.video_id]))
        if best is None or auc > best[1]:
            best = (tc, auc, r)
    tc, _, rv = best
    cn = va[va.subset == "CN"].video_id
    thr = threshold_at_fpr(unknown_as_zero([rv[v]["score"] for v in cn]), target_fpr)
    rt = run_variant("R-full", {v: objs[v] for v in te.video_id}, th, cfg, tc)
    s = np.array([rt[v]["score"] for v in te.video_id], float)
    op = operating_point(yt, unknown_as_zero(s), te.subset.to_numpy(), thr)
    return dict(setting=label, tau_c=tc, AUROC=auroc(yt, unknown_as_zero(s)), video_cov=float(np.isfinite(s).mean()),
                TPR=op["TPR"], FPR_CN=op["FPR_CN"], FPR_HN=op["FPR_HN"])


def with_cfg(**kw):
    c = copy.deepcopy(cfg0)
    for k, v in kw.items():
        if k == "Ws":
            c["engine"]["windows"]["short"] = v
        elif k == "Wg":
            c["engine"]["windows"]["long"] = v
        elif k == "v6":
            c["interaction"]["v6_min_cause_s"] = v
        elif k == "alpha":
            c["engine"]["alpha"] = v
        elif k == "min_scenes":
            c["engine"]["min_scenes_theta"] = v
    return c


base = objs_with()
rows = [run("baseline", cfg0, base)]
grid = dict(min_scenes=[10, 50], alpha=[0.005, 0.05])           # registered (§8 M09)
if a.adjacent:
    grid = dict(Ws=[0.25, 0.75], Wg=[1.0, 2.0], v6=[1.5, 3.0], alpha=[0.005, 0.05])
if a.full:
    grid = dict(Ws=[0.25, 0.75, 1.0], Wg=[1.0, 2.0, 3.0], v6=[1.5, 3.0], alpha=[0.005, 0.05])
for k, vals in grid.items():
    for v in vals:
        rows.append(run(f"{k}={v}", with_cfg(**{k: v}), base))
if a.full:
    for fpr in (0.05, 0.20):
        rows.append(run(f"target_fpr={fpr}", cfg0, base, fpr))
    for ma in (0.0005, 0.005):
        rows.append(run(f"min_area={ma * 100:.2f}%", cfg0, objs_with(min_area=ma)))
    for cf in (0.1, 0.3, 0.5):
        rows.append(run(f"tau_conf={cf}", cfg0, objs_with(conf_floor=cf)))
df = pd.DataFrame(rows)
b = df.iloc[0]
df["dAUROC"] = df.AUROC - b.AUROC
tag = "full" if a.full else ("adjacent" if a.adjacent else "registered")
df.to_csv(wd(cfg0, "results") / f"sensitivity_{tag}.csv", index=False)
print(df.round(3).to_string())
