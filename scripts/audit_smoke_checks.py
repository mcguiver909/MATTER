"""Read-only checks for the MATTER pilot audit (12/12). Writes nothing except the report given by --out.

Run on the server AFTER `62_pilot_context.py --limit 60` (or the full 62) and, optionally, 64:

  python audit_smoke_checks.py --repo ~/ghj/matter --work ./work_v1b \
      --cand ./work_v1b/pilot/candidates_dev.pkl --raw ./work_v1b/raw --out ./work_v1b/pilot/audit_smoke.md

It never reads the test split (it only looks at the videos in the candidate table, which 62 restricts to train/val).
Measures (each maps to an issue ID of MATTER_CODE_AUDIT_REPORT.md):
  A  feature dimension, NaN/Inf, constant features, missing-bit rates per subset/kind        (§3, §14)
  B  label counts, duplicate violations per expert event, videos without candidates          (I-07, I-13)
  C  re-check present under area>0 runs but reported missing (min-area key mismatch)          (I-03)
  D  geometry step at the flow frame vs the first step (flow unit factor)                     (I-01)
  E  relinked_near: share of flagged candidates far (>0.5 s) from any merged-segment start    (I-05)
  F  reliability r by label (does low r select violations?)                                   (I-09)
  G  CN videos with candidates vs CN videos in the table given by --videos (FP/video denominator) (I-11)
"""
from __future__ import annotations
import argparse
import gzip
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    p.add_argument("--cand", required=True)
    p.add_argument("--raw", required=True)
    p.add_argument("--videos", default=None, help="videos.pkl (optional, for G)")
    p.add_argument("--max-videos", type=int, default=60)
    p.add_argument("--min-area", type=float, default=0.001)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    sys.path.insert(0, str(Path(a.repo).expanduser()))
    from matter.context import FEATURES, MISSING_BITS, judged
    from matter.measure.existence import present_runs
    from matter.pilot import evidence_reliability, auroc

    df = pd.read_pickle(a.cand)
    assert "split" not in df or not (df.split == "test").any(), "test rows in the candidate table"
    L = ["# Audit smoke checks (read-only)", "", f"candidates {len(df)} from {df.video_id.nunique()} videos", ""]

    # A
    X = df[FEATURES].to_numpy(float)
    L += ["## A. Features", f"- columns in FEATURES: {len(FEATURES)} (missing bits {len(MISSING_BITS)}, "
          f"non-bit {len(FEATURES) - len(MISSING_BITS)})",
          f"- NaN {int(np.isnan(X).sum())}, Inf {int(np.isinf(X).sum())}"]
    rows = []
    for j, f in enumerate(FEATURES):
        x = X[:, j]
        vals, cnt = np.unique(np.round(x[np.isfinite(x)], 6), return_counts=True)
        top = cnt.max() / max(cnt.sum(), 1) if len(cnt) else 1.0
        rows.append((f, float(np.nanstd(x)), float(top), len(vals)))
    const = [r for r in rows if r[1] < 1e-9 or r[2] > 0.99]
    L += [f"- constant or >99% one value: {', '.join(f'{r[0]} ({100 * r[2]:.0f}%)' for r in const) or 'none'}"]
    L += ["", "| missing bit | " + " | ".join(f"{s}/{k}" for s in ("P", "HN", "CN") for k in ("D", "A", "R")) + " |",
          "|---|" + "---|" * 9]
    for b in MISSING_BITS:
        cells = []
        for s in ("P", "HN", "CN"):
            for k in ("D", "A", "R"):
                m = (df.subset == s) & (df.kind == k)
                cells.append(f"{df.loc[m, b].mean():.2f} (n={int(m.sum())})" if m.any() else "-")
        L.append(f"| {b} | " + " | ".join(cells) + " |")
    L.append("")

    # B
    L += ["## B. Labels", "| subset | " + " | ".join(["violation", "normal", "unknown"]) + " |", "|---|---|---|---|"]
    for s in ("P", "HN", "CN"):
        d = df[df.subset == s]
        L.append(f"| {s} | " + " | ".join(str(int((d.label == x).sum())) for x in ("violation", "normal", "unknown")) + " |")
    v = df[(df.label == "violation") & (df.gt_idx >= 0)]
    per_ev = v.groupby(["video_id", "gt_idx"]).size()
    L += [f"- expert events with >=1 violation candidate: {len(per_ev)}; with >1: {int((per_ev > 1).sum())} "
          f"(max {int(per_ev.max()) if len(per_ev) else 0}); violation candidates of other prompts than the most common one "
          f"per event: {int(v.groupby(['video_id', 'gt_idx']).prompt.nunique().gt(1).sum())} events", ""]

    # C-F need raw
    vids = df.video_id.drop_duplicates().sample(frac=1, random_state=0).head(a.max_videos)
    mism, n_ck, steps, rel_far, rel_n = 0, 0, [], 0, 0
    raw_dir = Path(a.raw)
    for vid in vids:
        f = raw_dir / f"{vid}.pkl.gz"
        if not f.exists():
            continue
        with gzip.open(f, "rb") as g:
            P = pickle.load(g)
        fps, T = float(P["fps"]), int(P["n_native"])
        rc = P.get("recheck", {}) or {}
        S = np.asarray(P.get("frame_idx", []))
        d = df[df.video_id == vid]
        for c in d.itertuples():
            tr = P["tracks"][int(c.track)]
            if not judged(tr):
                continue
            t = int(round(c.t * fps))
            # C: is there a re-check of this track within +-2 frames of the candidate under area>0 runs?
            if c.kind in ("D", "A") and c.reseg_missing == 1:
                kind = "vanish" if c.kind == "D" else "appear"
                near = [k for k in rc if k[0] == tr["obj_id"] and k[1] == kind and abs(int(k[2]) - t) <= 2]
                n_ck += 1
                mism += bool(near)
            # D: geometry step at the candidate's flow frame vs the first step
            if len(S) > 2 and c.flow_missing == 0:
                ref = int(round(c.t_v * fps)) - 1 if c.kind in ("D", "R") else t     # ref_t of context()
                i = int(np.clip(np.searchsorted(S, ref, side="right") - 1, 0, len(S) - 2))
                steps.append((S[i + 1] - S[i]) / max(S[1] - S[0], 1))
            # E: relinked_near far from any merged-segment start
            if c.relinked_near == 1:
                rel_n += 1
                ls = tr.get("link_score")
                starts = [s for s, _ in present_runs(np.asarray(ls) < 1.0)] if ls is not None else []
                rel_far += not any(abs(s - t) <= int(0.5 * fps) for s in starts)
    L += ["## C. Re-check key mismatch",
          f"- candidates with reseg_missing=1 checked: {n_ck}; of these a re-check of the same track/kind exists within "
          f"+-2 frames: {mism} ({100 * mism / max(n_ck, 1):.1f}%)", ""]
    st = np.array(steps)
    L += ["## D. Flow unit factor (true step / first step used in flow_mag_pre)",
          (f"- n {len(st)}; median {np.median(st):.2f}; share != 1: {100 * np.mean(np.abs(st - 1) > 1e-6):.1f}%; "
           f"p5/p95 {np.percentile(st, 5):.2f}/{np.percentile(st, 95):.2f}") if len(st) else "- no flow candidates", ""]
    L += ["## E. relinked_near", f"- flagged {rel_n}; >0.5 s from any merged-segment start: {rel_far}", ""]

    # F
    r = evidence_reliability(df)
    viol = (df.label == "violation").to_numpy(); cn = ((df.label == "normal") & (df.subset == "CN")).to_numpy()
    L += ["## F. Reliability r by label",
          f"- mean r: violation {r[viol].mean():.3f} (n={viol.sum()}), CN-normal {r[cn].mean():.3f} (n={cn.sum()})",
          f"- AUROC of (1 - r) for violation vs CN-normal: {auroc(viol[viol | cn], 1 - r[viol | cn]):.3f} "
          "(> 0.5 means abstaining on low r removes violations first)",
          f"- occluder_missing: violation {df.occluder_missing[viol].mean():.2f}, CN-normal {df.occluder_missing[cn].mean():.2f}", ""]

    # G
    if a.videos:
        V = pd.read_pickle(a.videos)
        V = V[V.video_id.isin(set(df.video_id)) | (V.split.isin(["train", "val"]) & V.subset.isin(["CN"]))]
        n_cn = int(((V.subset == "CN") & V.split.isin(["train", "val"])).sum())
        n_cn_c = df[df.subset == "CN"].video_id.nunique()
        L += ["## G. CN denominator", f"- CN dev videos {n_cn}; with >=1 candidate {n_cn_c} "
              "(64/65 divide FP by the second number; with --limit this compares against all CN dev videos)", ""]
    Path(a.out).write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
