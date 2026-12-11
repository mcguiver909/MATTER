"""Diagnostic (12/11): do the learned detectors fit train much better than val (overfitting)?

The trained fusion heads were never saved (10_train_fusion.py keeps only val/test scores), so the heads are
re-trained here with the same config and seeds, and the run is checked against the stored val scores
("logged val AUROC" from fusion_scores_e3_cf.pkl, val rows only). Losses are reported at the chosen epoch:
the focal loss the heads were trained with (gamma from config) and plain BCE, on train and on val.

Re-trains the fusion head exactly as 10_train_fusion.py does (same config, seeds, early stopping on val AUROC) for
the baseline (M0: VideoMAE feature only) and ours (M4: + MATTER 41-d), and reports AUROC on train and val at the
chosen epoch, for two kinds of train features:
  plain : train rows from the VideoMAE model fine-tuned on those same videos (videomae_e3.npz)
          -> train AUROC shows how well VideoMAE + head memorised the training labels
  cf    : cross-fitted train rows (videomae_e3_cf.npz, each fold from a model that did not see it)
          -> what the fusion head actually trains on in the paper's numbers
Also the VideoMAE score alone without any head is not available (the fine-tuned classifier head is not stored).
CPU is enough (frozen 768-d features). Reads nothing from test.

  python scripts/47_train_vs_val.py $S paths.work=./work_v1b     # M4 with the v1b MATTER vector
"""
import numpy as np
import pandas as pd
from _common import parser, setup, videos, wd, EVAL_SUBSETS


def fit(Xv_tr, Xf_tr, y_tr, Xv_va, Xf_va, y_va, cfg, seed):
    import torch
    from sklearn.metrics import roc_auc_score
    from matter.models.fusion import build, focal_loss
    c = cfg["fusion"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_aux = 0 if Xf_tr is None else Xf_tr.shape[1]
    if n_aux:
        mu, sd = Xf_tr.mean(0), Xf_tr.std(0) + 1e-6
        Xf_tr, Xf_va = (Xf_tr - mu) / sd, (Xf_va - mu) / sd
    T = lambda a: None if a is None else torch.tensor(a, dtype=torch.float32)
    vtr, ftr, ytr, vva, fva = T(Xv_tr), T(Xf_tr), T(y_tr), T(Xv_va), T(Xf_va)
    model = build(n_aux, c["hidden"], c["rule_proj"], c["dropout"])
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    best, best_state, bad, best_ep = -1, None, 0, 0
    n = len(ytr)
    yva = torch.tensor(y_va, dtype=torch.float32)
    curve = []
    for ep in range(c["epochs"]):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, c["batch_size"]):
            b = perm[i:i + c["batch_size"]]
            lg = model(vtr[b], None if ftr is None else ftr[b])
            loss = focal_loss(lg, ytr[b], c["focal_gamma"])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            lt_, lv_ = model(vtr, ftr), model(vva, fva)
            lv = lv_.numpy()
            curve.append(dict(epoch=ep, train_focal=float(focal_loss(lt_, ytr, c["focal_gamma"])),
                              val_focal=float(focal_loss(lv_, yva, c["focal_gamma"])),
                              train_auroc=roc_auc_score(y_tr, lt_.numpy()), val_auroc=roc_auc_score(y_va, lv)))
        auc = curve[-1]["val_auroc"]
        if auc > best:
            best, bad, best_ep = auc, 0, ep
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= c["patience"]:
                break
    model.load_state_dict(best_state)
    model.eval()
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    with torch.no_grad():
        lt, lv = model(vtr, ftr), model(vva, fva)
        yva = torch.tensor(y_va, dtype=torch.float32)
        loss = dict(train_focal=float(focal_loss(lt, ytr, c["focal_gamma"])), val_focal=float(focal_loss(lv, yva, c["focal_gamma"])),
                    train_bce=float(bce(lt, ytr)), val_bce=float(bce(lv, yva)))
    return roc_auc_score(y_tr, lt.numpy()), best, best_ep, loss, curve


def main():
    p = parser(__doc__)
    a, cfg = setup(p)
    V = videos(cfg)
    V = V[V.subset.isin(EVAL_SUBSETS)]
    F = wd(cfg, "features")
    fr = np.load(F / "rule_features.npz", allow_pickle=True)
    ri = {k: i for i, k in enumerate(fr["ids"])}
    rows, curves = [], []
    logged = {}
    fs = wd(cfg, "results") / "fusion_scores_e3_cf.pkl"
    if fs.exists():
        from sklearn.metrics import roc_auc_score
        L = pd.read_pickle(fs)
        L = L[(L.split == "val") & L.model.isin(["M0", "M4"])]               # val rows only, never test
        yv = dict(zip(V.video_id, (V.subset == "P").astype(int)))
        for (m, sd), d in L.groupby(["model", "seed"]):
            logged[({"M0": "baseline (M0)", "M4": "ours (M4)"}[m], sd)] = roc_auc_score([yv[v] for v in d.video_id], d.score)
    for tag in ("", "_cf"):
        f = F / f"videomae_e3{tag}.npz"
        if not f.exists():
            print("missing", f)
            continue
        fv = np.load(f, allow_pickle=True)
        vi = {k: i for i, k in enumerate(fv["ids"])}
        D = V[V.video_id.isin(vi) & V.video_id.isin(ri)]
        X = {s: D[D.split == s] for s in ("train", "val")}
        y = {s: (X[s].subset == "P").to_numpy(float) for s in X}
        gv = lambda d: fv["v"][[vi[x] for x in d.video_id]]
        for name, key in (("baseline (M0)", None), ("ours (M4)", "matter")):
            gf = (lambda d: None) if key is None else (lambda d: fr[key][[ri[x] for x in d.video_id]].astype(np.float32))
            for seed in cfg["fusion"]["seeds"]:
                tr, va, ep, loss, curve = fit(gv(X["train"]), gf(X["train"]), y["train"], gv(X["val"]), gf(X["val"]), y["val"],
                                 cfg, seed)
                ftag = "plain" if not tag else "cross-fitted"
                curves += [dict(features=ftag, model=name, seed=seed, **r_) for r_ in curve]
                rows.append(dict(features=ftag, model=name, seed=seed,
                                 train_auroc=tr, val_auroc=va, logged_val_auroc=logged.get((name, seed), np.nan),
                                 best_epoch=ep, **loss))
                print(f"{rows[-1]['features']:12s} {name:14s} seed {seed}: AUROC train {tr:.3f} val {va:.3f} "
                      f"(logged {rows[-1]['logged_val_auroc']:.3f}) | focal loss train {loss['train_focal']:.4f} "
                      f"val {loss['val_focal']:.4f} | BCE train {loss['train_bce']:.3f} val {loss['val_bce']:.3f} "
                      f"(epoch {ep})", flush=True)
    R = pd.DataFrame(rows)
    S = R.groupby(["features", "model"])[["train_auroc", "val_auroc", "logged_val_auroc", "train_focal", "val_focal",
                                           "train_bce", "val_bce"]].mean()
    S["auroc_gap"] = S.train_auroc - S.val_auroc
    S["bce_gap"] = S.val_bce - S.train_bce
    print("\nmean over seeds (E3: P vs HN+CN); logged = AUROC of the stored val scores (cross-fitted run)")
    print(S.round(4).to_string())
    print(f"n train {len(X['train'])}, n val {len(X['val'])}")
    R.to_csv(wd(cfg, "results") / "train_vs_val.csv", index=False)
    Cv = pd.DataFrame(curves)
    Cv.to_csv(wd(cfg, "results") / "train_vs_val_curves.csv", index=False)
    print("\nloss curves (mean over seeds, cross-fitted features): epoch, train focal, val focal, train AUROC, val AUROC")
    for name in ("baseline (M0)", "ours (M4)"):
        d = Cv[(Cv.features == "cross-fitted") & (Cv.model == name)].groupby("epoch").mean(numeric_only=True)
        print(name)
        for ep, r_ in d.iterrows():
            print(f"  {int(ep):2d}  {r_.train_focal:.4f}  {r_.val_focal:.4f}  {r_.train_auroc:.3f}  {r_.val_auroc:.3f}")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
        for name, col in (("baseline (M0)", "C0"), ("ours (M4)", "C1")):
            d = Cv[(Cv.features == "cross-fitted") & (Cv.model == name)].groupby("epoch").mean(numeric_only=True)
            ax[0].plot(d.index, d.train_focal, col, label=f"{name} train")
            ax[0].plot(d.index, d.val_focal, col, ls="--", label=f"{name} val")
            ax[1].plot(d.index, d.train_auroc, col, label=f"{name} train")
            ax[1].plot(d.index, d.val_auroc, col, ls="--", label=f"{name} val")
        ax[0].set(xlabel="epoch", ylabel="focal loss", title="fusion head loss (cross-fitted train features)")
        ax[1].set(xlabel="epoch", ylabel="AUROC", title="E3 AUROC")
        ax[1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(wd(cfg, "results") / "train_vs_val_curves.png", dpi=150)
        print("-> train_vs_val_curves.png")
    except Exception as e:
        print("no plot:", e)


if __name__ == "__main__":
    main()
