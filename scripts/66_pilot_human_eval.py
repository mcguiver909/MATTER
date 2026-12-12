"""Pilot: evaluate against the completed blind human sheet: "human-verified candidate evaluation" (the rows are automatic
candidates of 62, so this is NOT the true-oracle evaluation).

  python scripts/66_pilot_human_eval.py $S --sheet <work>/pilot/sheet_dev_done.csv [--sheet-b ..._B_done.csv] [--split dev]

The sheet is 63's CSV with human_cause (and optionally human_time, human_object_ok, human_confidence, annotator) filled.
Mapping human_cause -> label: real_vanish / real_appear / occlusion_no_return -> violation; occlusion_return /
exit_frame / carried_by_hand / into_container / segmentation_failure / id_switch / other -> normal;
unobservable -> excluded (counted). Joins the sheet rows through the key file (cand_id) to the OOF scores of 64
(results/oof_scores.pkl) and reports, per model: AUROC/AP violation vs normal on HUMAN labels, per-human-cause false
positive rate at the dev tau, agreement between heuristic cause and human cause (confusion table), inter-annotator
agreement and Cohen's kappa on the rows of sheet B, and 'human_time' rows whose time differs from the candidate by > 0.5 s (candidate
generation missed the true moment). Writes <work>/pilot/results/human_eval.md.
"""
from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd

from _common import parser, setup, md_table  # noqa: E402
from matter.config import work_dir  # noqa: E402
from matter.pilot import auroc, ap, tau_fp_per_video  # noqa: E402

VIOL = {"real_vanish", "real_appear", "occlusion_no_return"}
NORM = {"occlusion_return", "exit_frame", "carried_by_hand", "into_container", "segmentation_failure", "id_switch", "other"}


def cohen_kappa(a, b) -> float:
    a, b = np.asarray(a, str), np.asarray(b, str)
    po = float((a == b).mean())
    pe = float(sum((a == c).mean() * (b == c).mean() for c in set(a) | set(b)))
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def to_label(c):
    return "violation" if c in VIOL else "normal" if c in NORM else "excluded"


def main():
    p = parser("pilot human eval")
    p.add_argument("--sheet", required=True)
    p.add_argument("--sheet-b", default=None)
    p.add_argument("--key", default=None)
    p.add_argument("--split", default="dev")
    a, cfg = setup(p)
    pd_ = work_dir(cfg, "pilot"); rd = pd_ / "results"
    H = pd.read_csv(a.sheet)
    H = H[H.human_cause.fillna("").str.strip() != ""]
    H["human_cause"] = H.human_cause.str.strip()
    unknown = sorted(set(H.human_cause) - VIOL - NORM - {"unobservable"})
    assert not unknown, f"human_cause outside the vocabulary: {unknown}"
    H["human_label"] = H.human_cause.map(to_label)
    df = pd.read_pickle(pd_ / f"candidates_{a.split}.pkl")
    oof = pd.read_pickle(rd / "oof_scores.pkl")
    key = ["video_id", "track", "kind", "t"]
    idx = oof["index"].copy()
    for m, s in oof["oof"].items():
        idx[f"score_{m}"] = s
    df = df.merge(idx, on=key, how="left")
    K = pd.read_csv(a.key or pd_ / f"sheet_{a.split}_key.csv")
    df["_t"], K["_t"] = df.t.round(4), K.t.round(4)
    K = K[["cand_id", "video_id", "track", "kind", "_t", "stratum", "heuristic_cause"]].merge(df, on=["video_id", "track", "kind", "_t"], how="left")
    J = H.drop(columns=["video_id", "kind", "t"]).merge(K, on="cand_id", how="left", validate="one_to_one")
    L = ["# Human-verified candidate evaluation (automatic candidates, human labels; small sample, exploratory)", "",
         f"rows annotated {len(H)}, joined to candidates {int(J.score_supervised.notna().sum()) if 'score_supervised' in J else 0}",
         f"excluded (unobservable): {int((H.human_label == 'excluded').sum())}", ""]
    if a.sheet_b:
        B = pd.read_csv(a.sheet_b)
        B = B[B.human_cause.fillna("").str.strip() != ""]
        D = H.merge(B[["cand_id", "human_cause"]].assign(human_cause=lambda d: d.human_cause.str.strip()), on="cand_id", suffixes=("", "_b"))
        if len(D):
            la, lb = D.human_label, D.human_cause_b.map(to_label)
            L += [f"double annotation: {len(D)} rows; cause agreement {100 * (D.human_cause == D.human_cause_b).mean():.0f}%, kappa {cohen_kappa(D.human_cause, D.human_cause_b):.2f}; "
                  f"violation/normal/excluded agreement {100 * (la == lb).mean():.0f}%, kappa {cohen_kappa(la, lb):.2f}", ""]
    # heuristic vs human cause
    if "heuristic_cause" in J:
        ct = pd.crosstab(J.heuristic_cause.fillna("(violation/unknown)"), J.human_cause)
        L += ["## heuristic cause (rows) vs human cause (cols)", md_table(ct), ""]
    # time disagreement
    if "human_time" in J:
        ht = pd.to_numeric(J.human_time, errors="coerce")
        far = (ht - J.t).abs() > 0.5
        L += [f"human time given for {int(ht.notna().sum())} rows; differs from candidate time by > 0.5 s in {int((far & ht.notna()).sum())} "
              "(candidate generation missed the moment)", ""]
    # per-model metrics on human labels
    lab = J.human_label.values
    m_ = np.isin(lab, ["violation", "normal"])
    y = (lab[m_] == "violation").astype(int)
    cn_all = df[df.subset == "CN"]
    L += ["## per-model (human labels)", "| model | n | AUROC | AP | " + " | ".join(f"FP@tau {c}" for c in sorted(NORM)) + " | viol recall@tau |", "|---|---|---|---|" + "---|" * (len(NORM) + 1)]
    for m in oof["oof"]:
        col = f"score_{m}"
        if col not in J or J[col].isna().all():
            continue
        s = J[col].values[m_]
        ok = np.isfinite(s)
        tau = tau_fp_per_video(np.nan_to_num(cn_all[col].values, nan=-1e9), cn_all.video_id.values, 0.1)
        row = [m, int(ok.sum()), f"{auroc(y[ok], s[ok]):.3f}" if len(np.unique(y[ok])) == 2 else "n/a", f"{ap(y[ok], s[ok]):.3f}" if y[ok].sum() else "n/a"]
        for c in sorted(NORM):
            mc = (J.human_cause.values[m_] == c) & ok
            row.append(f"{(s[mc] > tau).mean():.2f} (n={int(mc.sum())})" if mc.any() else "n/a")
        mv = (y == 1) & ok
        row.append(f"{(s[mv] > tau).mean():.2f}" if mv.any() else "n/a")
        L.append("| " + " | ".join(str(x) for x in row) + " |")
    out = rd / "human_eval.md"
    out.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L)); print("wrote", out)


if __name__ == "__main__":
    main()
