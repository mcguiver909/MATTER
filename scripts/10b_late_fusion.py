"""M4-late: M0's score corrected by a fixed MATTER evidence summary (pre-registration 12/07 §12).

    logit(M4-late) = b0 + b1·z(M0 logit) + b2·z(has event) + b3·z(top Z) + b4·z(log(1 + #events))
                     + b5·z(trusted-window fraction)

Videos where MATTER could check nothing (no trusted window) all have the same summary, so they keep M0's
ordering; a checked video moves with its evidence: up with trusted events, and possibly down when windows were
checked and no event was found. Everything is fixed here, before any result after the 12/08 changes is seen:
  * summary = 4 values read from the 41-d MATTER vector (features.py layout): any trusted event (counts 0–17),
    strongest-event Z (index 24), log(1 + total trusted events), fraction of trusted windows (index 40);
  * stacker = L2 logistic regression, C = 1.0, inputs standardised with train statistics;
  * train M0 logits are out-of-fold: the M0 head is retrained 5 times per seed, each time without one scene fold
    (the same scene folds as the cross-fitted VideoMAE features, 09b) and early-stopped on val exactly like M0;
    the held-out fold gets that model's logit. Val / test use M0's own logits from 10_train_fusion.py, so
    M4-late − M0 is the MATTER correction only;
  * one stacker per seed; rows are appended to fusion_scores_<task><tag>.pkl as model "M4-late", so 11 and 26
    evaluate it like every other fusion model;
  * the same stacker on the ablated MATTER vectors gives M4-late-mat / -I / -V6 / -Unknown (one condition removed,
    same out-of-fold M0 logits), so the condition-removal table exists for whichever M4 is the main one. Selection rule (§12): the main M4 is whichever of M4 and M4-late
    has the higher mean val E3 AUROC; both are reported on test.
Run after 10_train_fusion.py with the same --task / --vfeat-tag."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from _common import parser, setup, videos, vmae_labeled, wd, EVAL_SUBSETS
from matter.data.splits import crossfit_folds
from matter.models.fusion import train_eval

SUMMARY = ["has_event", "top_Z", "log_n_events", "trusted_window_frac"]
VARIANTS = {"M4-late": "matter", "M4-late-mat": "abl_nomat", "M4-late-I": "abl_noI", "M4-late-V6": "abl_noV6",
            "M4-late-Unknown": "abl_nounknown"}


def summary(f41: np.ndarray) -> np.ndarray:
    """Fixed 4-value evidence summary from the 41-d MATTER vector (layout in matter/features.py)."""
    f41 = np.asarray(f41, float)
    n_ev = np.expm1(f41[:, 0:18]).sum(1)
    return np.c_[(n_ev > 0.5).astype(float), np.where(n_ev > 0.5, f41[:, 24], 0.0), np.log1p(n_ev), f41[:, 40]]


def fit_stacker(m0_tr, s_tr, y_tr, C=1.0):
    X = np.c_[m0_tr, s_tr]
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-9] = 1.0
    clf = LogisticRegression(C=C, max_iter=1000).fit((X - mu) / sd, y_tr)
    return lambda m0, s: clf.decision_function((np.c_[m0, s] - mu) / sd), clf.coef_.ravel(), float(clf.intercept_[0])


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--task", default="e3", choices=["e3", "e4"])
    p.add_argument("--vfeat-tag", default="")
    p.add_argument("--nfolds", type=int, default=5)
    a, cfg = setup(p)
    TAG = f"_{a.vfeat_tag}" if a.vfeat_tag else ""
    R = wd(cfg, "results")
    fpath = R / f"fusion_scores_{a.task}{TAG}.pkl"
    fus = pd.read_pickle(fpath)
    fus = fus[~fus.model.isin(list(VARIANTS))]
    fv = np.load(wd(cfg, "features") / f"videomae_{a.task}{TAG}.npz", allow_pickle=True)
    fr = np.load(wd(cfg, "features") / "rule_features.npz", allow_pickle=True)
    vi = {k: i for i, k in enumerate(fv["ids"])}
    ri = {k: i for i, k in enumerate(fr["ids"])}
    V = videos(cfg)
    V = V[V.subset.isin(EVAL_SUBSETS) & V.video_id.isin(vi) & V.video_id.isin(ri)]
    y_of = (lambda d: (d.subset == "P").to_numpy(float)) if a.task == "e3" else \
        (lambda d: d.subset.isin(["P", "HN"]).to_numpy(float))
    X = {s: V[V.split == s] for s in ("train", "val", "test")}
    lab = vmae_labeled(cfg, a.task)
    tr_lab = lab[lab.split == "train"]
    fold_of = dict(zip(tr_lab.video_id, crossfit_folds(tr_lab, a.nfolds, cfg["data"]["seed"])))
    tr = X["train"]
    folds = np.array([fold_of.get(v, -1) for v in tr.video_id])
    assert (folds >= 0).all(), "train videos without a cross-fit fold (splits changed?)"
    gv = lambda d: fv["v"][[vi[x] for x in d.video_id]]
    variants = {n: k for n, k in VARIANTS.items() if k in fr.files}
    SV = {n: {s: summary(fr[k][[ri[x] for x in d.video_id]]) for s, d in X.items()} for n, k in variants.items()}
    y_tr, y_va = y_of(tr), y_of(X["val"])

    rows, coefs = [], []
    for seed in cfg["fusion"]["seeds"]:
        oof = np.full(len(tr), np.nan)
        for k in range(a.nfolds):
            hold = folds == k
            lt, _, _ = train_eval(gv(tr[~hold]), None, y_tr[~hold], gv(X["val"]), None, y_va,
                                  gv(tr[hold]), None, cfg, seed)
            oof[hold] = lt
        m0 = {s: fus[(fus.model == "M0") & (fus.seed == seed) & (fus.split == s)].set_index("video_id")
              .reindex(X[s].video_id).score.to_numpy(float) for s in ("val", "test")}
        assert all(np.isfinite(v).all() for v in m0.values()), "M0 scores missing: run 10_train_fusion.py first"
        auc_0 = roc_auc_score(y_va, m0["val"])
        for name, S in SV.items():
            pred, coef, b0 = fit_stacker(oof, S["train"], y_tr)
            for s in ("val", "test"):
                sc = pred(m0[s], S[s])
                rows += [dict(video_id=v, model=name, seed=seed, split=s, score=float(x))
                         for v, x in zip(X[s].video_id, sc)]
            auc_l = roc_auc_score(y_va, pred(m0["val"], S["val"]))
            coefs.append(dict(model=name, seed=seed, intercept=b0, **dict(zip(["M0_logit"] + SUMMARY, coef)),
                              oof_M0_train_AUROC=roc_auc_score(y_tr, oof), val_M0=auc_0, val_AUROC=auc_l,
                              val_has_event_rate=float(S["val"][:, 0].mean())))
            print(f"{name} seed {seed}: val AUROC {auc_l:.4f} (M0 {auc_0:.4f}); coef "
                  + ", ".join(f"{n} {c:+.3f}" for n, c in zip(["M0"] + SUMMARY, coef)), flush=True)
    pd.concat([fus, pd.DataFrame(rows)], ignore_index=True).to_pickle(fpath)
    pd.DataFrame(coefs).to_csv(R / f"m4_late_{a.task}{TAG}.csv", index=False)
    print("written:", fpath, R / f"m4_late_{a.task}{TAG}.csv")
