"""Fine-tune VideoMAE-B once per label definition (plan §4.4) and store 768-d features:
  --task e3 : conservation violation (P) vs rest (P, HN, CN)   -> E1, E2, E3
  --task e4 : any violation (P + HN) vs normal (CN)             -> E4

Cross-fitted train features (code review 12/06, item 2): features of train videos taken from the model fine-tuned
on those same videos already fit the labels, so the fusion head can ignore the auxiliary MATTER vector and
M4 - M0 shrinks. With --fold k the model is fine-tuned on the train scenes of the other folds (same val for early
stopping) and only fold k's train videos are extracted; 09b_crossfit_features.py then puts the five folds into
the train rows of the full model's feature file (val / test rows stay from the full model).
  CUDA_VISIBLE_DEVICES=k python scripts/09_train_videomae.py --task e3 --fold k     (k = 0..4)
"""
import numpy as np
from _common import parser, setup, videos, wd, vmae_labeled
from matter.data.splits import crossfit_folds
from matter.models.videomae import finetune, extract_features

p = parser(__doc__)
p.add_argument("--task", default="e3", choices=["e3", "e4"])
p.add_argument("--skip-train", action="store_true")
p.add_argument("--fold", type=int, default=None, help="cross-fit fold to hold out (0..nfolds-1)")
p.add_argument("--nfolds", type=int, default=5)
p.add_argument("--labeled-only", action="store_true", help="full model: extract P / HN / CN only (not *_rest)")
a, cfg = setup(p)
lab = vmae_labeled(cfg, a.task)
tr, va = lab[lab.split == "train"], lab[lab.split == "val"]
if a.fold is None:
    fit, out, fname = tr, str(wd(cfg, "videomae", a.task)), f"videomae_{a.task}.npz"
    V = videos(cfg)
    ext = lab if a.labeled_only else V[V.video_path.fillna("") != ""]
else:
    assert 0 <= a.fold < a.nfolds
    fold = crossfit_folds(tr, a.nfolds, cfg["data"]["seed"])
    fit, ext = tr[fold != a.fold], tr[fold == a.fold]
    assert not set(fit.scene) & set(ext.scene)
    out, fname = str(wd(cfg, "videomae", f"{a.task}_fold{a.fold}")), f"videomae_{a.task}_fold{a.fold}.npz"
    print(f"fold {a.fold}/{a.nfolds}: fine-tune on {len(fit)} train videos, extract {len(ext)} "
          f"(positives {int(fit.y.sum())} / {int(ext.y.sum())})", flush=True)
if not a.skip_train:
    print("best val AUROC", finetune(fit.video_path.tolist(), fit.y.tolist(), va.video_path.tolist(), va.y.tolist(),
                                     cfg, out))
feats = extract_features(ext.video_path.tolist(), out, cfg)
np.savez(wd(cfg, "features") / fname, ids=ext.video_id.to_numpy(), v=feats)
print("features", feats.shape, "->", fname)
