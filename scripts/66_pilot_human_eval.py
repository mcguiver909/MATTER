"""Pilot: evaluate against the completed human sheet (True-oracle / human-cause evaluation).

  python scripts/66_pilot_human_eval.py $S --sheet <work>/pilot/sheet_dev_done.csv [--split dev]

The sheet is 63's CSV with human_cause (and optionally human_time, human_object_ok, human_confidence, annotator) filled.
Mapping human_cause -> label: real_vanish / real_appear / occlusion_no_return -> violation; occlusion_return /
exit_frame / carried_by_hand / into_container / segmentation_failure / id_switch / other -> normal;
unobservable -> excluded (counted). Joins the sheet rows to the OOF scores of 64 (results/oof_scores.pkl) by
(video_id, track, kind, t) and reports, per model: AUROC/AP violation vs normal on HUMAN labels, per-human-cause false
positive rate at the dev tau, agreement between heuristic cause and human cause (confusion table), inter-annotator
agreement on rows rated twice, and 'human_time' rows whose time differs from the candidate by > 0.5 s (candidate
generation missed the true moment). Writes <work>/pilot/results/human_eval.md.
"""
from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd

from _common import parser, setup  # noqa: E402
from matter.config import work_dir  # noqa: E402
from matter.pilot import auroc, ap, tau_fp_per_video  # noqa: E402

VIOL = {"real_vanish", "real_appear", "occlusion_no_return"}
NORM = {"occlusion_return", "exit_frame", "carried_by_hand", "into_container", "segmentation_failure", "id_switch", "other"}


def main():
    p = parser("pilot human eval")
    p.add_argument("--sheet", required=True)
    p.add_argument("--split", default="dev")
    a, cfg = setup(p)
    pd_ = work_dir(cfg, "pilot"); rd = pd_ / "results"
    H = pd.read_csv(a.sheet)
    H = H[H.human_cause.fillna("").str.strip() != ""]
    H["human_label"] = H.human_cause.map(lambda c: "violation" if c in VIOL else "normal" if c in NORM else "excluded")
    df = pd.read_pickle(pd_ / f"candidates_{a.split}.pkl")
    oof = pd.read_pickle(rd / "oof_scores.pkl")
    key = ["video_id", "track", "kind", "t"]
    idx = oof["index"].copy()
    for m, s in oof["oof"].items():
        idx[f"score_{m}"] = s
    df = df.merge(idx, on=key, how="left")
    df["t"] = df.t.round(2)
    H["t"] = H.t.round(2)
    # track id is not in the sheet; join on video_id, kind, prompt, obj_id, t
    J = H.merge(df, on=["video_id", "kind", "prompt", "obj_id", "t"], how="left", suffixes=("", "_cand"))
    L = ["# Human-sheet evaluation (True-oracle verification; small sample, exploratory)", "",
         f"rows annotated {len(H)}, joined to candidates {int(J.score_supervised.notna().sum()) if 'score_supervised' in J else 0}",
         f"excluded (unobservable): {int((H.human_label == 'excluded').sum())}", ""]
    # inter-annotator agreement on duplicates
    dup = H[H.duplicated(["video_id", "kind", "prompt", "obj_id", "t"], keep=False)]
    if len(dup):
        g = dup.groupby(["video_id", "kind", "prompt", "obj_id", "t"]).human_cause.agg(lambda x: len(set(x)) == 1)
        L += [f"inter-annotator: {len(g)} rows rated twice, cause agreement {100 * g.mean():.0f}%", ""]
    # heuristic vs human cause
    if "heuristic_cause_hidden" in J:
        ct = pd.crosstab(J.heuristic_cause_hidden.fillna("(violation/unknown)"), J.human_cause)
        L += ["## heuristic cause (rows) vs human cause (cols)", ct.to_markdown() if hasattr(ct, "to_markdown") else ct.to_string(), ""]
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
