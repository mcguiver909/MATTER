"""Training curves of the learned heads (T13), from the logs of 64: one line per scene fold.

  python scripts/72_training_curves.py $S [--table candidates|oracle] [--models supervised,mlp,...]

Logistic heads (L-BFGS): weighted training objective per iteration (there is no validation loss during the fit; the final
train / validation BCE of each fold is written in the panel). MLP: per-epoch train and inner-validation BCE (inner = 10%
of the training scenes, used for early stopping) and AUROC; the dot marks the restored epoch.
Writes <work>/pilot[/<table>]/figs/curves_<model>.png and checks that every fold has a log and a checkpoint.
"""
from __future__ import annotations
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from _common import parser, setup  # noqa: E402
from matter.config import work_dir  # noqa: E402

COL = ["#2a6fbb", "#d1622b", "#2f8f5b", "#8a55b5", "#b58a1a", "#4aa3a8", "#b5466e"]


def main():
    p = parser("training curves")
    p.add_argument("--table", default="candidates")
    p.add_argument("--models", default="")
    a, cfg = setup(p)
    root = work_dir(cfg, "pilot") if a.table == "candidates" else work_dir(cfg, "pilot", a.table)
    figs = root / "figs"; figs.mkdir(exist_ok=True)
    rows = []
    for md in sorted((root / "training_logs").iterdir()):
        if a.models and md.name not in a.models.split(","):
            continue
        runs = []
        for d in sorted(md.glob("fold_*/seed_*")):
            m, s = pd.read_csv(d / "metrics.csv"), json.loads((d / "summary.json").read_text())
            rows.append(dict(model=md.name, run=f"{d.parent.name}/{d.name}", checkpoint=(d / "best_checkpoint.joblib").exists(), log_rows=len(m), converged=s.get("info_converged")))
            runs.append((int(d.parent.name.split("_")[1]), m, s))
        if not runs or not any(c in runs[0][1] for c in ("objective", "common_val")):
            continue
        is_mlp = "common_val" in runs[0][1]
        fig, ax = plt.subplots(1, 3 if is_mlp else 1, figsize=(15 if is_mlp else 7, 4), squeeze=False); ax = ax[0]
        for k, m, s in runs:
            c = COL[k % len(COL)]
            if is_mlp:
                e = int(s["info_best_epoch"])
                for x, col, t in ((ax[0], "common_train", "training BCE (unweighted)"), (ax[1], "common_val", "inner-validation BCE"), (ax[2], "val_auroc", "inner-validation AUROC")):
                    x.plot(m.epoch, m[col], color=c, lw=1.8, label=f"fold {k}"); x.plot(e, m[col].iloc[e], "o", color=c, ms=6); x.set_title(t, fontsize=10); x.set_xlabel("epoch")
            else:
                ax[0].plot(m.iteration, m.objective, color=c, lw=1.8, label=f"fold {k}: final BCE train {s.get('bce_train', float('nan')):.2f} / val {s.get('bce_val', float('nan')):.2f}")
                ax[0].set_title("weighted training objective", fontsize=10); ax[0].set_xlabel("L-BFGS iteration")
        for x in ax:
            x.grid(alpha=0.2); x.spines[["top", "right"]].set_visible(False)
        ax[0].legend(fontsize=8, frameon=False)
        fig.suptitle(f"{md.name} ({a.table} table)", fontsize=11); fig.tight_layout(); fig.savefig(figs / f"curves_{md.name}.png", dpi=130); plt.close(fig)
    R = pd.DataFrame(rows); R.to_csv(figs / "training_runs.csv", index=False)
    print(R.groupby("model").agg(runs=("run", "size"), checkpoints=("checkpoint", "sum"), log_rows=("log_rows", "mean")).to_string())
    assert R.checkpoint.all(), "missing checkpoints"
    print("wrote", figs)


if __name__ == "__main__":
    main()
