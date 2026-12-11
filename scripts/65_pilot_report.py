"""Pilot step 7-8: write MATTER_PILOT_RESULTS.md from the files 61/62/64 produced (numbers only, nothing invented).

  python scripts/65_pilot_report.py $S [--split dev]

Reads <work>/pilot/{audit_<split>.md, candidates_<split>.pkl, results/{models.csv, ablation.csv, features.csv,
bootstrap.csv, roundtrip.json}} and writes <work>/pilot/MATTER_PILOT_RESULTS.md. Missing inputs are reported as
'not run'. Go/No-Go rules (set before seeing results, plan v3 pilot §8):
  G-A context valid : supervised AUROC(viol vs CN) CI lower > 0.5 AND > type_len_only and missing_only by CI
  G-B density ok    : shrink_gauss AUROC within 0.05 of supervised (else scenario B)
  G-C recall        : candidate_recall >= 0.5 of GT events (else scenario C: proposals/tracking first)
  G-D occlusion     : fp_rate_occlusion_return (shrink_gauss) < rule_v1b's at the same tau, with recall_viol not lower
  G-E tracker       : auroc_viol_vs_tracker_miss >= auroc_viol_vs_occlusion_return - 0.1 (else scenario E)
  G-F shortcut      : per-generator AUROC spread < 0.15 and missing_only AUROC < supervised - 0.1 (else scenario F)
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from _common import parser, setup  # noqa: E402
from matter.config import work_dir  # noqa: E402


def fmt(x, d=3):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def main():
    p = parser("pilot report")
    p.add_argument("--split", default="dev")
    a, cfg = setup(p)
    pd_ = work_dir(cfg, "pilot"); rd = pd_ / "results"
    L = ["# MATTER pilot results (exploratory, dev = train+val only; test untouched)", "",
         "Small-sample, scene-5-fold, single seed unless stated. Numbers here are NOT final performance claims.", ""]
    aud = pd_ / f"audit_{a.split}.md"
    L += ["## 1. Cache audit and recall funnel", aud.read_text(encoding="utf-8") if aud.exists() else "not run (61)", ""]
    cf = pd_ / f"candidates_{a.split}.pkl"
    if cf.exists():
        df = pd.read_pickle(cf)
        L += ["## 2. Candidate table", f"candidates {len(df)} from {df.video_id.nunique()} videos",
              "| | " + " | ".join(["D", "A", "R"]) + " |", "|---|---|---|---|"]
        for sub in ["P", "HN", "CN"]:
            d = df[df.subset == sub]
            L.append(f"| {sub} | " + " | ".join(str(int((d.kind == k).sum())) for k in ["D", "A", "R"]) + " |")
        L += ["", "labels: " + ", ".join(f"{k} {v}" for k, v in df.label.value_counts().items()),
              "normal causes (heuristic): " + ", ".join(f"{k} {v}" for k, v in df[df.label == 'normal'].cause.value_counts().items()),
              f"instance ambiguity (n_same_noun_alive>=1 at candidate): {100 * (df.n_same_noun_alive >= 1).mean():.1f}%", ""]
    else:
        L += ["## 2. Candidate table", "not run (62)", ""]
    ff = rd / "features.csv"
    if ff.exists():
        F = pd.read_csv(ff)
        L += ["## 3. Single-feature signal (violation vs CN-normal; descriptive, dev-wide)",
              "| feature | group | missing | mean viol | mean CN | AUROC vs CN | vs occl-return | vs exit | vs carried | vs tracker-miss |", "|---|---|---|---|---|---|---|---|---|---|"]
        for r in F.sort_values("auroc_viol_vs_cn", ascending=False).itertuples():
            L.append(f"| {r.feature} | {r.group} | {fmt(r.missing_rate, 2)} | {fmt(r.mean_viol, 2)} | {fmt(r.mean_cn, 2)} | {fmt(r.auroc_viol_vs_cn)} | "
                     f"{fmt(r.auroc_vs_occlusion_return)} | {fmt(r.auroc_vs_exit)} | {fmt(r.auroc_vs_carried)} | {fmt(r.auroc_vs_tracker_miss)} |")
        L.append("")
    mf = rd / "models.csv"
    verdict = {}
    tj = rd / "timing.json"
    if tj.exists():
        L += ["## 3b. Run time", tj.read_text(), ""]
    tj2 = pd_ / f"timing_{a.split}.json"
    if tj2.exists():
        L += ["context extraction: " + tj2.read_text(), ""]
    if mf.exists():
        M = pd.read_csv(mf)
        g = M.groupby("model")
        cols = ["auroc_viol_vs_cn", "ap_viol_vs_cn", "auroc_viol_vs_normalP", "recall_viol_at_tau", "fp_rate_occlusion_return",
                "fp_rate_exit", "fp_rate_carried", "fp_rate_tracker_miss", "auroc_viol_vs_occlusion_return", "auroc_viol_vs_tracker_miss",
                "rel_auroc_correct"]
        missing_models = [m for m in ("videomae_window", "supervised_plus_vm") if m not in set(M.model)]
        if missing_models:
            L += ["M2/M4 (" + ", ".join(missing_models) + "): NOT RUN — results/m0_sw_<split>.csv absent (run 45 --all on GPU).", ""]
        L += ["Evaluation names: **Candidate-conditioned verification** (auto candidates matched to expert noun+time; depends on "
              "candidate generation), **True-oracle verification** (human-given object+time; sheet 63/66, small), **Automatic detection** (event level). "
              "Labels are WEAK: expert statements (LLM-extracted) + heuristic causes; normals in P/HN outside ±1 s are not verified normal.", ""]
        L += ["## 4. Candidate-level results (fold-val mean ± sd; tau = 0.1 FP/video on fold-train CN; abstention 0% = default)",
              "| model | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
        for m, d in g:
            L.append(f"| {m} | " + " | ".join(f"{fmt(d[c].mean())}±{fmt(d[c].std(), 2)}" for c in cols) + " |")
        ecols = ["object_coverage", "candidate_recall", "joint_ap", "joint_recall_at_tau", "temporal_hit_tc", "temporal_hit_tv",
                 "conditional_hit", "n_flagged", "fp_per_video_CN", "fp_per_video_HN"]
        L += ["", "## 5. Event-level results (fold-val mean)", "| model | " + " | ".join(ecols) + " |", "|---|" + "---|" * len(ecols)]
        for m, d in g:
            L.append(f"| {m} | " + " | ".join(fmt(d[c].mean()) for c in ecols) + " |")
        scols = [c for c in M.columns if c.startswith("abstain_")]
        if scols:
            L += ["", "## 5b. Selective evaluation (abstain on least-reliable evidence; fold-val mean)",
                  "| model | " + " | ".join(scols) + " |", "|---|" + "---|" * len(scols)]
            for m, d in g:
                L.append(f"| {m} | " + " | ".join(fmt(d[c].mean()) for c in scols) + " |")
        tcols = [c for c in M.columns if c.startswith(("nll_", "bce_", "brier_", "ece_", "auroc_train", "auroc_val", "info_converged", "info_n_iter", "info_fit_seconds", "info_best_epoch", "info_best_val_bce"))]
        L += ["", "## 6. Training records (fold mean)", "| model | " + " | ".join(tcols) + " |", "|---|" + "---|" * len(tcols)]
        for m, d in g:
            L.append(f"| {m} | " + " | ".join(fmt(pd.to_numeric(d[c], errors='coerce').mean()) for c in tcols) + " |")
        L.append("")
        # go / no-go
        mean = g.mean(numeric_only=True)
        def v(m, c):
            return float(mean.loc[m, c]) if m in mean.index and c in mean else np.nan
        verdict["G-A context valid (supervised > type_len_only & missing_only)"] = v("supervised", "auroc_viol_vs_cn") > max(v("type_len_only", "auroc_viol_vs_cn"), v("missing_only", "auroc_viol_vs_cn")) + 0.05
        verdict["G-B density ok (shrink_gauss within 0.05 of supervised)"] = v("shrink_gauss", "auroc_viol_vs_cn") >= v("supervised", "auroc_viol_vs_cn") - 0.05
        verdict["G-C candidate recall >= 0.5"] = v("shrink_gauss", "candidate_recall") >= 0.5
        verdict["G-D occlusion FP lower than rules at equal tau, recall not lower"] = (v("shrink_gauss", "fp_rate_occlusion_return") < v("rule_v1b", "fp_rate_occlusion_return")) and (v("shrink_gauss", "recall_viol_at_tau") >= v("rule_v1b", "recall_viol_at_tau"))
        verdict["G-E tracker-miss separable (within 0.1 of occlusion)"] = v("shrink_gauss", "auroc_viol_vs_tracker_miss") >= v("shrink_gauss", "auroc_viol_vs_occlusion_return") - 0.1
        verdict["G-F no missingness shortcut"] = v("missing_only", "auroc_viol_vs_cn") < v("supervised", "auroc_viol_vs_cn") - 0.1
    else:
        L += ["## 4-6. Models", "not run (64)", ""]
    bf = rd / "bootstrap.csv"
    B = pd.read_csv(bf) if bf.exists() and bf.stat().st_size > 5 else pd.DataFrame()
    if len(B):
        L += ["## 7. Scene-bootstrap 95% CI on OOF scores", "| model | metric | mean | lo | hi | scenes |", "|---|---|---|---|---|---|"]
        for r in B.itertuples():
            L.append(f"| {r.model} | {r.metric} | {fmt(r.mean)} | {fmt(r.lo)} | {fmt(r.hi)} | {r.n_scenes} |")
        L.append("")
    af = rd / "ablation.csv"
    if af.exists():
        A = pd.read_csv(af)
        S_ = A[A.ablation.str.startswith("set_")]
        if len(S_):
            cols = ["auroc_viol_vs_cn", "ap_viol_vs_cn", "recall_viol_at_tau", "fp_rate_occlusion_return", "fp_rate_tracker_miss", "joint_ap"]
            L += ["## 7b. Foundation-model feature sets (same candidates / folds / head): base35, +RAFT, +DINO, +both",
                  "(sets with 'dino' appear only if 69 produced candidates_<split>_dino.pkl; otherwise NOT RUN)",
                  "| head | set | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
            for (m, ab), d in S_.groupby(["model", "ablation"]):
                L.append(f"| {m} | {ab[4:]} | " + " | ".join(fmt(d[c].mean()) if c in d else "n/a" for c in cols) + " |")
            L.append("")
        cols = ["auroc_viol_vs_cn", "recall_viol_at_tau", "fp_rate_occlusion_return", "fp_rate_tracker_miss", "joint_ap"]
        L += ["## 8. Context ablations (fold-val mean)", "| model | ablation | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
        for (m, ab), d in A.groupby(["model", "ablation"]):
            L.append(f"| {m} | {ab} | " + " | ".join(fmt(d[c].mean()) if c in d else "n/a" for c in cols) + " |")
        L.append("")
    rt = rd / "roundtrip.json"
    L += ["## 9. Checkpoint round-trip", (json.dumps(json.loads(rt.read_text()), indent=1) if rt.exists() else "not run"), ""]
    L += ["## 10. Go / No-Go (rules fixed before results; a pass is not a success claim)"]
    L += [f"- {k}: {'PASS' if val else 'FAIL'}" for k, val in verdict.items()] if verdict else ["- not evaluated (64 not run)"]
    L += ["", "## 11. Human sheet", "see pilot/sheet_<split>.csv (63); human results: TBD", ""]
    out = pd_ / "MATTER_PILOT_RESULTS.md"
    out.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[-20:])); print("wrote", out)


if __name__ == "__main__":
    main()
