"""Fusion classifier F (plan §4.4). All comparison models share this head and differ only in f.

z_v = LN(v_768);  z_s = GELU(W_s f) (f -> 64);  h = Dropout(GELU(W_h [z_v; z_s])) (832 -> 256);  logit = W_o h
M0 uses v only (768 -> 256 -> 1). Trained with focal loss on logits; features are precomputed and frozen.
"""
from __future__ import annotations
import numpy as np


def build(n_aux: int, hidden=256, proj=64, dropout=0.3):
    import torch.nn as nn

    class Fusion(nn.Module):
        def __init__(self):
            super().__init__()
            self.ln = nn.LayerNorm(768)
            self.aux = nn.Sequential(nn.Linear(n_aux, proj), nn.GELU()) if n_aux else None
            self.head = nn.Sequential(nn.Linear(768 + (proj if n_aux else 0), hidden), nn.GELU(),
                                      nn.Dropout(dropout), nn.Linear(hidden, 1))

        def forward(self, v, f=None):
            import torch
            z = self.ln(v)
            if self.aux is not None:
                z = torch.cat([z, self.aux(f)], -1)
            return self.head(z).squeeze(-1)

    return Fusion()


def focal_loss(logits, y, gamma=2.0, pos_weight=None):
    import torch
    import torch.nn.functional as F
    bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none", pos_weight=pos_weight)
    p = torch.sigmoid(logits)
    pt = torch.where(y > 0.5, p, 1 - p)
    return ((1 - pt) ** gamma * bce).mean()


def train_eval(Xv_tr, Xf_tr, y_tr, Xv_va, Xf_va, y_va, Xv_te, Xf_te, cfg: dict, seed: int):
    """Train on train, early-stop on val AUROC, return test logits (and val logits)."""
    import torch
    from sklearn.metrics import roc_auc_score
    c = cfg["fusion"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_aux = 0 if Xf_tr is None else Xf_tr.shape[1]
    # standardise aux features with train statistics (fill values such as −1 included)
    if n_aux:
        mu, sd = Xf_tr.mean(0), Xf_tr.std(0) + 1e-6
        Xf_tr, Xf_va, Xf_te = [(x - mu) / sd for x in (Xf_tr, Xf_va, Xf_te)]
    T = lambda a: None if a is None else torch.tensor(a, dtype=torch.float32, device=dev)
    vtr, ftr, ytr = T(Xv_tr), T(Xf_tr), T(y_tr)
    vva, fva, vte, fte = T(Xv_va), T(Xf_va), T(Xv_te), T(Xf_te)
    model = build(n_aux, c["hidden"], c["rule_proj"], c["dropout"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    best, best_state, bad = -1, None, 0
    n = len(ytr)
    for ep in range(c["epochs"]):
        model.train()
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, c["batch_size"]):
            b = perm[i:i + c["batch_size"]]
            lg = model(vtr[b], None if ftr is None else ftr[b])
            if c.get("loss", "focal") == "bce":
                loss = torch.nn.functional.binary_cross_entropy_with_logits(lg, ytr[b])
            else:
                loss = focal_loss(lg, ytr[b], c["focal_gamma"])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            lv = model(vva, fva).cpu().numpy()
        auc = roc_auc_score(y_va, lv) if len(np.unique(y_va)) == 2 else 0
        if auc > best:
            best, bad = auc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= c["patience"]:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return model(vte, fte).cpu().numpy(), model(vva, fva).cpu().numpy(), best
