"""Fine-tune VideoMAE-B once per label definition (plan §4.4) and store 768-d features of every video:
  --task e3 : conservation violation (P) vs rest (P, HN, CN)   -> E1, E2, E3
  --task e4 : any violation (P + HN) vs normal (CN)             -> E4
"""
import numpy as np
from _common import parser, setup, videos, wd
from matter.models.videomae import finetune, extract_features

p = parser(__doc__)
p.add_argument("--task", default="e3", choices=["e3", "e4"])
p.add_argument("--skip-train", action="store_true")
a, cfg = setup(p)
V = videos(cfg)
V = V[V.video_path.fillna("") != ""]
lab = V[V.subset.isin(["P", "HN", "CN"])]
y = (lab.subset == "P") if a.task == "e3" else lab.subset.isin(["P", "HN"])
lab = lab.assign(y=y.astype(int))
tr, va = lab[lab.split == "train"], lab[lab.split == "val"]
out = str(wd(cfg, "videomae", a.task))
if not a.skip_train:
    print("best val AUROC", finetune(tr.video_path.tolist(), tr.y.tolist(), va.video_path.tolist(), va.y.tolist(), cfg, out))
feats = extract_features(V.video_path.tolist(), out, cfg)
np.savez(wd(cfg, "features") / f"videomae_{a.task}.npz", ids=V.video_id.to_numpy(), v=feats)
print("features", feats.shape)
