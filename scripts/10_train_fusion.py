"""Fusion head F on frozen VideoMAE features + auxiliary vectors; 3 seeds, early stopping on val AUROC.
All models share F and differ only in the auxiliary vector (plan §4.4, §5.1):
  M0 (none)  M0+Cap (512)  M0+Qual (8)  M0+Raw-q (21)  M0+Raw-q+ (48)  M3 (41, R-mat)  M4 (41, R-full)
  M0+Liq (1, liquid track present; main liquid control)  M0+Mat4 (4, material presence; supplementary)
  M4 ablations (plan §5.3): -mat, -I, -V6, -Unknown, -cam (feature variants) and -focal (BCE loss)
  --sizes: classifier-size check (projection, hidden) ∈ {(32,128), (64,256), (128,256)} on M4
  --task e4: same models on E4 labels with the E4 VideoMAE features ((P + HN) vs CN)
  --vfeat-tag cf: cross-fitted train features (09 --fold k, 09b), so the auxiliary vector is not ignored
"""
import numpy as np
import pandas as pd
from _common import parser, setup, videos, wd, EVAL_SUBSETS
from matter.models.fusion import train_eval

p = parser(__doc__)
p.add_argument("--task", default="e3", choices=["e3", "e4"])
p.add_argument("--models", default="all", help="comma list or 'all' / 'required' (M0, M4, M0+Raw-q+)")
p.add_argument("--sizes", action="store_true")
p.add_argument("--vfeat-tag", default="", help="'cf': cross-fitted train features (09 --fold, 09b); output gets _cf")
a, cfg = setup(p)
V = videos(cfg)
V = V[V.subset.isin(EVAL_SUBSETS)]
TAG = f"_{a.vfeat_tag}" if a.vfeat_tag else ""
fv = np.load(wd(cfg, "features") / f"videomae_{a.task}{TAG}.npz", allow_pickle=True)
fr = np.load(wd(cfg, "features") / "rule_features.npz", allow_pickle=True)
vi = {k: i for i, k in enumerate(fv["ids"])}
ri = {k: i for i, k in enumerate(fr["ids"])}
V = V[V.video_id.isin(vi) & V.video_id.isin(ri)]
y_of = (lambda d: (d.subset == "P").to_numpy(float)) if a.task == "e3" else (lambda d: d.subset.isin(["P", "HN"]).to_numpy(float))
X = {s: V[V.split == s] for s in ("train", "val", "test")}
MODELS = {"M0": None, "M0+Cap": "cap", "M0+Qual": "qual", "M0+Raw-q": "raw_q", "M0+Raw-q+": "raw_q_plus",
          "M3": "m3", "M4": "matter", "M4-mat": "abl_nomat", "M4-I": "abl_noI", "M4-V6": "abl_noV6",
          "M4-Unknown": "abl_nounknown", "M4-cam": "abl_nocam", "M4-focal": "matter",
          "M0+Liq": "liq1", "M0+Mat4": "mat4"}
if a.models == "required":
    MODELS = {k: MODELS[k] for k in ("M0", "M4", "M0+Raw-q+", "M0+Liq")}
elif a.models != "all":
    MODELS = {k: MODELS[k] for k in a.models.split(",")}
runs = [(n, key, None) for n, key in MODELS.items() if key is None or key in fr.files]
missing = [n for n, key in MODELS.items() if key is not None and key not in fr.files]
if missing:
    print("skipped (features not built):", missing)
if a.sizes:
    runs += [(f"M4[{pj},{hd}]", "matter", (pj, hd)) for pj, hd in ((32, 128), (64, 256), (128, 256))]
rows = []
for name, key, size in runs:
    c = {**cfg, "fusion": dict(cfg["fusion"])}
    if name == "M4-focal":
        c["fusion"]["loss"] = "bce"
    if size:
        c["fusion"]["rule_proj"], c["fusion"]["hidden"] = size
    for seed in cfg["fusion"]["seeds"]:
        gv = lambda d: fv["v"][[vi[x] for x in d.video_id]]
        gf = (lambda d: None) if key is None else (lambda d: fr[key][[ri[x] for x in d.video_id]].astype(np.float32))
        hd = wd(cfg, "results") / "heads"
        hd.mkdir(parents=True, exist_ok=True)
        safe = name.replace("[", "_").replace("]", "").replace(",", "_").replace("+", "p")
        lt, lv, best = train_eval(gv(X["train"]), gf(X["train"]), y_of(X["train"]), gv(X["val"]), gf(X["val"]),
                                  y_of(X["val"]), gv(X["test"]), gf(X["test"]), c, seed,
                                  curve_path=hd / f"{safe}_{a.task}{TAG}_seed{seed}_curve.csv",
                                  save_path=hd / f"{safe}_{a.task}{TAG}_seed{seed}.pt")
        for split, d, lg in (("val", X["val"], lv), ("test", X["test"], lt)):
            rows += [dict(video_id=v, model=name, seed=seed, split=split, score=float(s)) for v, s in zip(d.video_id, lg)]
        print(f"{name} seed {seed}: val AUROC {best:.4f}", flush=True)
pd.DataFrame(rows).to_pickle(wd(cfg, "results") / f"fusion_scores_{a.task}{TAG}.pkl")
