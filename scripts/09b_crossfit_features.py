"""Assemble cross-fitted VideoMAE features (code review 12/06, item 2): every train P / HN / CN video gets the
feature of the fold model that never saw it (09 --fold k); all other rows keep the full model's feature.
Writes features/videomae_<task>_cf.npz; use it with 10_train_fusion.py --vfeat-tag cf and 11_evaluate.py
--fusion-tag cf. Stops if a train video is missing or appears in two folds."""
import numpy as np
from _common import parser, setup, wd, vmae_labeled
from matter.data.splits import crossfit_folds

p = parser(__doc__)
p.add_argument("--task", default="e3", choices=["e3", "e4"])
p.add_argument("--nfolds", type=int, default=5)
a, cfg = setup(p)
F = wd(cfg, "features")
full = np.load(F / f"videomae_{a.task}.npz", allow_pickle=True)
ids, v = full["ids"], full["v"].copy()
idx = {k: i for i, k in enumerate(ids)}
lab = vmae_labeled(cfg, a.task)
tr = lab[lab.split == "train"]
fold_of = dict(zip(tr.video_id, crossfit_folds(tr, a.nfolds, cfg["data"]["seed"])))
seen = {}
for k in range(a.nfolds):
    f = np.load(F / f"videomae_{a.task}_fold{k}.npz", allow_pickle=True)
    for vid, x in zip(f["ids"], f["v"]):
        assert vid in idx, f"{vid} (fold {k}) not in the full feature file"
        assert vid not in seen, f"{vid} in folds {seen[vid]} and {k}"
        assert fold_of.get(vid) == k, f"{vid}: fold file {k}, expected {fold_of.get(vid)} (splits changed?)"
        v[idx[vid]] = x
        seen[vid] = k
missing = set(tr.video_id) - set(seen)
assert not missing, f"{len(missing)} train videos without a cross-fitted feature, e.g. {sorted(missing)[:3]}"
np.savez(F / f"videomae_{a.task}_cf.npz", ids=ids, v=v, crossfit_ids=np.array(sorted(seen)))
print(f"cross-fitted {len(seen)} train videos from {a.nfolds} folds; other {len(ids) - len(seen)} rows from the "
      f"full model -> videomae_{a.task}_cf.npz")
