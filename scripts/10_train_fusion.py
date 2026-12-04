"""Fusion head F on frozen VideoMAE features + rule features; 3 seeds, early stopping on val AUROC.

Models (same head, only the auxiliary vector f differs):
  M0        VideoMAE only
  M0+Raw-q  + 21-d raw quantity statistics           (does the rule structure matter, or just the signals?)
  M0+Raw-q+ + 48-d raw statistics incl. quality / alignment (information-matched control)
  M4        + 41-d f_MATTER                            (main)
"""
import numpy as np
import pandas as pd
from _common import parser, setup, videos, work_dir
from matter.models.fusion import train_eval

a, cfg = setup(parser(__doc__))
V = videos(cfg)
V = V[V.subset.isin(["P", "HN", "CN"])]
fv = np.load(work_dir(cfg, "features") / "videomae.npz", allow_pickle=True)
fr = np.load(work_dir(cfg, "features") / "rule_features.npz", allow_pickle=True)
vi = {k: i for i, k in enumerate(fv["ids"])}
ri = {k: i for i, k in enumerate(fr["ids"])}
V = V[V.video_id.isin(vi) & V.video_id.isin(ri)]
X = {s: V[V.split == s] for s in ("train", "val", "test")}
models = {"M0": None, "M0+Raw-q": "raw_q", "M0+Raw-q+": "raw_q_plus", "M4": "matter"}
rows = []
for name, key in models.items():
    for seed in cfg["fusion"]["seeds"]:
        get_v = lambda d: fv["v"][[vi[x] for x in d.video_id]]
        get_f = (lambda d: None) if key is None else (lambda d: fr[key][[ri[x] for x in d.video_id]].astype(np.float32))
        lt, lv, best = train_eval(get_v(X["train"]), get_f(X["train"]), (X["train"].subset == "P").to_numpy(float),
                                  get_v(X["val"]), get_f(X["val"]), (X["val"].subset == "P").to_numpy(float),
                                  get_v(X["test"]), get_f(X["test"]), cfg, seed)
        for split, d, lg in (("val", X["val"], lv), ("test", X["test"], lt)):
            rows += [dict(video_id=v, model=name, seed=seed, split=split, score=float(s)) for v, s in zip(d.video_id, lg)]
        print(f"{name} seed {seed}: val AUROC {best:.4f}")
pd.DataFrame(rows).to_pickle(work_dir(cfg, "results") / "fusion_scores.pkl")
