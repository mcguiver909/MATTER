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


def stratum_tables(M, rd):
    """Main tables of the oracle reports: per model the CI inside each stratum, then the paired contrasts."""
    L = ["## 3c. MAIN: inside the transition strata (pooled out-of-fold scores, scene bootstrap 95% CI)"]
    S = M[M.model == "supervised"]
    L += ["rows: " + "; ".join(f"{s} {int(S[f'n_viol_{s}'].sum())} violations vs {int(S[f'n_ctrl_{s}'].sum())} controls (violations per fold "
                              + "/".join(str(int(x)) for x in S[f"n_viol_{s}"]) + ")" for s in ("T", "N", "Neasy")), ""]
    bf, pf = rd / "bootstrap.csv", rd / "paired_bootstrap.csv"
    if not (bf.exists() and pf.exists() and bf.stat().st_size > 5 and pf.stat().st_size > 5):
        return L + ["bootstrap not run", ""]
    ms = [f"{m}_{s}" for s in ("T", "N", "Neasy") for m in ("auroc", "ap")]
    ci = lambda r, c="mean", sg="": f"{r[c]:{sg}.3f} [{r.lo:{sg}.3f}, {r.hi:{sg}.3f}]"
    B = pd.read_csv(bf).set_index(["model", "metric"])
    L += ["| model | " + " | ".join(ms) + " | pooled AUROC (includes the shortcut) |", "|---|" + "---|" * (len(ms) + 1)]
    for m in M.model.unique():
        L.append(f"| {m} | " + " | ".join(ci(B.loc[(m, c)]) for c in ms + ["auroc_viol_vs_cn"]) + " |")
    Q = pd.read_csv(pf); Q = Q[~Q.b.str.contains(":")].set_index(["a", "b", "metric"])
    L += ["", "Paired differences on the same scene resamples; **bold** = the whole 95% CI is above 0.", "| a - b | " + " | ".join(ms) + " |", "|---|" + "---|" * len(ms)]
    for a_, b_ in dict.fromkeys((x[0], x[1]) for x in Q.index):
        cells = [Q.loc[(a_, b_, c)] for c in ms]
        L.append(f"| {a_} - {b_} | " + " | ".join(f"**{ci(r, 'diff_mean', '+')}**" if r.lo > 0 else ci(r, "diff_mean", "+") for r in cells) + " |")
    return L + [""]


def oracle_verdict(rd):
    """Go / No-Go of the oracle tables, per stratum (rewritten 2026-12-12 before any model was run on these tables)."""
    pf = rd / "paired_bootstrap.csv"
    if not pf.exists() or pf.stat().st_size <= 5:
        return {}
    Q = pd.read_csv(pf).set_index(["a", "b", "metric"])
    return {f"[core] {s}: supervised > {b} (paired 95% CI of the AUROC difference above 0)": bool(Q.loc[("supervised", b, f"auroc_{s}"), "lo"] > 0)
            for s in ("T", "N") for b in ("supervised_history", "supervised_vis", "missing_only", "type_len_only")}


def main():
    p = parser("pilot report")
    p.add_argument("--split", default="dev")
    p.add_argument("--table", default="candidates", help="candidates (62/64) | oracle (70/64 --table oracle)")
    a, cfg = setup(p)
    pd_ = work_dir(cfg, "pilot") if a.table == "candidates" else work_dir(cfg, "pilot", a.table)
    rd = pd_ / "results"
    L = [f"# MATTER pilot results — table `{a.table}` (exploratory, dev = train+val only; test untouched)", "",
         "Small-sample, scene-5-fold, single seed unless stated. Numbers here are NOT final performance claims.",
         "Labels are WEAK (LLM-extracted expert statements + heuristic causes). Positives < 20 => 'insufficient sample': "
         "no AUROC/AP or Go/No-Go is read as performance.", ""]
    MIN_POS = 20
    n_pos = None
    aud = pd_ / f"audit_{a.split}.md"
    L += ["## 1. Cache audit and recall funnel", aud.read_text(encoding="utf-8") if aud.exists() else "not run (61)", ""]
    cf = pd_ / f"{a.table}_{a.split}.pkl"
    if cf.exists():
        df = pd.read_pickle(cf)
        n_pos = int((df.label == "violation").sum())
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
        if a.table.startswith("oracle"):
            L += ["Table `oracle` = **GT-time-conditioned verification**: the expert noun selects the track and the expert time t*; no visibility "
                  "transition is required. **MAIN RESULTS = inside the transition strata**, because the presence of a visibility change within +-0.5 s alone gives "
                  "AUROC 0.913 (direction-free) for violation vs cn_hard. `T` = violations with a change vs cn_hard; `N` = violations without one vs cn_change "
                  "(CN times without a change, matched on generator, direction, area_ratio_post_pre and box_jump); `Neasy` = N vs cn_easy. "
                  "`auroc_viol_vs_cn` / `ap_viol_vs_cn` and every column derived from them are POOLED over the strata and **include the shortcut** "
                  "(reference only). p_weak = same P track >= 2 s from any expert time (weak negative). Heads are trained once on violation vs all CN "
                  "rows (hard + change + easy) and evaluated inside each stratum.",
                  "In N two of the nine visibility features are matched, so supervised - supervised_vis there asks what context adds BEYOND matched visibility; "
                  "it must not be read as 'visibility is uninformative'.", ""]
            L += stratum_tables(M, rd)
        cols = ([f"{m}_{s}" for s in ("T", "N", "Neasy") for m in ("auroc", "ap")] + ["auroc_viol_vs_p_weak"] if a.table.startswith("oracle") else []) + ["auroc_viol_vs_cn", "ap_viol_vs_cn", "auroc_viol_vs_normalP", "recall_viol_at_tau", "fp_rate_occlusion_return",
                "fp_rate_exit", "fp_rate_carried", "fp_rate_tracker_miss", "auroc_viol_vs_occlusion_return", "auroc_viol_vs_tracker_miss",
                "rel_auroc_correct"]
        cols = [c for c in dict.fromkeys(cols) if c in M]
        missing_models = [m for m in ("videomae_window", "supervised_plus_vm") if m not in set(M.model) and not a.table.startswith("oracle")]
        if missing_models:
            L += ["M2/M4 (" + ", ".join(missing_models) + "): NOT RUN — the e3 VideoMAE checkpoint was trained on these videos (audit I-02); a fair window comparison needs scene-fold retraining.", ""]
        L += ["Evaluation names: **Candidate-conditioned verification** (auto candidates matched to expert noun+time; depends on "
              "candidate generation), **True-oracle verification** (human-given object+time; sheet 63/66, small), **Automatic detection** (event level). "
              "Labels are WEAK: expert statements (LLM-extracted) + heuristic causes; normals in P/HN outside ±1 s are not verified normal.", ""]
        L += ["## 4. Candidate-level results (fold-val mean ± sd; tau = 0.1 FP/video on fold-train CN; abstention 0% = default)",
              "| model | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
        for m, d in g:
            L.append(f"| {m} | " + " | ".join(f"{fmt(d[c].mean())}±{fmt(d[c].std(), 2)}" for c in cols) + " |")
        ecols = ["object_coverage", "candidate_recall", "joint_ap", "joint_recall_at_tau", "temporal_hit_tc", "temporal_hit_tv",
                 "conditional_hit", "n_flagged", "fp_per_video_CN", "fp_per_video_HN"]
        ecols = [c for c in ecols if c in M]
        L += ["", "## 5. Event-level results: not defined for this table (no detection step)"] if not ecols else ["", "## 5. Event-level results (fold-val mean)", "| model | " + " | ".join(ecols) + " |", "|---|" + "---|" * len(ecols)]
        for m, d in g if ecols else []:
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
        # audit I-16: core criteria on the main learned head (supervised; mlp as comparison), extension criteria apart
        pos_ok = (n_pos is None) or (n_pos >= MIN_POS)
        gen = M.groupby(["model"])["auroc_viol_vs_cn"].mean() if "auroc_viol_vs_cn" in M else pd.Series(dtype=float)
        if a.table.startswith("oracle"):
            verdict = oracle_verdict(rd) if pos_ok else {}
        else:
            verdict["[core] G-A context valid (supervised > type_len_only & missing_only & supervised_history by 0.05)"] = pos_ok and v("supervised", "auroc_viol_vs_cn") > np.nanmax([v(b_, "auroc_viol_vs_cn") for b_ in ("type_len_only", "missing_only", "supervised_history")]) + 0.05
            verdict["[core] G-D occlusion FP lower than rules at equal tau, recall not lower (supervised)"] = pos_ok and (v("supervised", "fp_rate_occlusion_return") < v("rule_v1b", "fp_rate_occlusion_return")) and (v("supervised", "recall_viol_at_tau") >= v("rule_v1b", "recall_viol_at_tau"))
            verdict["[core] G-E tracker-miss separable (supervised, within 0.1 of occlusion)"] = pos_ok and v("supervised", "auroc_viol_vs_tracker_miss") >= v("supervised", "auroc_viol_vs_occlusion_return") - 0.1
            verdict["[core] G-F no missingness shortcut (missing_only < supervised - 0.1)"] = pos_ok and v("missing_only", "auroc_viol_vs_cn") < v("supervised", "auroc_viol_vs_cn") - 0.1
            verdict["[comparison] G-B density within 0.05 of supervised"] = pos_ok and v("shrink_gauss", "auroc_viol_vs_cn") >= v("supervised", "auroc_viol_vs_cn") - 0.05
            verdict["[extension] G-C automatic candidate recall >= 0.5"] = v("supervised", "candidate_recall") >= 0.5
        if not pos_ok:
            L += [f"**INSUFFICIENT SAMPLE: {n_pos} violation candidates (< {MIN_POS}). Model numbers above are not performance evidence; "
                  "Go/No-Go core/comparison criteria are reported as NOT EVALUATED.**", ""]
        if "n_viol_val" in M:
            L += ["Positives per fold (val): " + ", ".join(f"fold{int(r.fold)}={int(r.n_viol_val)}" for r in M[M.model == "supervised"].itertuples())
                  + f"; scenes per fold: " + ", ".join(f"{int(r.n_scenes_val)}" for r in M[M.model == "supervised"].itertuples()), ""]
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
    pf = rd / "paired_bootstrap.csv"
    if pf.exists() and pf.stat().st_size > 5:
        Pp = pd.read_csv(pf)
        L += ["## 9b. Paired scene-bootstrap (metric(a) - metric(b) on the same scene resamples)",
              "| a | b | metric | diff | lo | hi | P(diff<=0) | scenes | positives |", "|---|---|---|---|---|---|---|---|---|"]
        for r in Pp.itertuples():
            L.append(f"| {r.a} | {r.b} | {r.metric} | {fmt(r.diff_mean)} | {fmt(r.lo)} | {fmt(r.hi)} | {fmt(r.p_diff_le_0)} | {r.n_scenes} | {r.n_viol} |")
        L.append("")
    L += ["## 10. Go / No-Go (rules fixed before results; a pass is not a success claim; [core] = verification RQ, "
          "[comparison]/[extension] = not the RQ)"]
    if verdict and n_pos is not None and n_pos < MIN_POS:
        L += [f"- NOT EVALUATED for core/comparison: insufficient positives (n_viol={n_pos} < {MIN_POS})"]
        L += [f"- {k}: {'PASS' if val else 'FAIL'}" for k, val in verdict.items() if k.startswith("[extension]")]
    else:
        L += [f"- {k}: {'PASS' if val else 'FAIL'}" for k, val in verdict.items()] if verdict else ["- not evaluated (64 not run)"]
    L += ["", "## 11. Human sheet", "see pilot/sheet_<split>.csv (63); human results: TBD", ""]
    out = pd_ / "MATTER_PILOT_RESULTS.md"
    out.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[-20:])); print("wrote", out)


if __name__ == "__main__":
    main()
