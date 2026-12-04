"""Fine-tune VideoMAE-B on 'conservation violation (P) vs rest' (train / val), then store 768-d features
of every video from the frozen fine-tuned encoder (plan §4.4)."""
import numpy as np
from _common import parser, setup, videos, work_dir
from matter.models.videomae import finetune, extract_features

p = parser(__doc__)
p.add_argument("--skip-train", action="store_true")
a, cfg = setup(p)
V = videos(cfg)
V = V[V.video_path.fillna("") != ""]
lab = V[V.subset.isin(["P", "HN", "CN"])]
tr, va = lab[lab.split == "train"], lab[lab.split == "val"]
out = str(work_dir(cfg, "videomae"))
if not a.skip_train:
    best = finetune(tr.video_path.tolist(), (tr.subset == "P").astype(int).tolist(),
                    va.video_path.tolist(), (va.subset == "P").astype(int).tolist(), cfg, out)
    print("best val AUROC", best)
feats = extract_features(V.video_path.tolist(), out, cfg)
np.savez(work_dir(cfg, "features") / "videomae.npz", ids=V.video_id.to_numpy(), v=feats)
print("features", feats.shape)
