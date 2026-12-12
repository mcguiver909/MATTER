"""Pilot step 1-2: raw cache audit + event recall funnel from tracks alone (no features, no model).

  python scripts/61_pilot_audit.py $S [--raw raw] [--split dev] [--limit N]

Reports (stdout + <work>/pilot/audit_<split>.md):
  - raw keys present / absent (DINO embeddings are not stored: identity context from embeddings needs GPU)
  - per-video track counts, judged tracks, explainer tracks, re-segmentation budget use
  - funnel on dev P videos with expert V1/V2 times: GT events -> object noun among judged tracks (exact / synonym)
    -> some visibility change of that noun within +-0.5 s (candidate exists) ; per kind (V1 / V2)
  - instance ambiguity: GT events whose noun has >=2 judged tracks alive at the expert time
  - candidate counts D/A/R per subset (upper bound of what the verifier will see)
"""
from __future__ import annotations
import gzip
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from _common import parser, setup, videos, smoke_subset, EVAL_SUBSETS  # noqa: E402
from matter.config import work_dir  # noqa: E402
from matter.context import judged, gt_all_patterns, EXPLAINERS  # noqa: E402
from matter.measure.existence import present_runs  # noqa: E402
from matter.eval.rave import load_synonyms, norm_noun  # noqa: E402

RAW_KEYS = ["fps", "n_native", "points", "valid", "flows", "dense_idx", "frame_idx", "tracks", "geo_shape",
            "frame_shape", "prompts", "recheck", "timing"]


def main():
    p = parser("pilot audit")
    p.add_argument("--raw", default="raw")
    p.add_argument("--split", default="dev")
    p.add_argument("--limit", type=int, default=0)
    a, cfg = setup(p)
    V = videos(cfg)
    splits = ["train", "val"] if a.split == "dev" else [a.split]
    V = V[V.split.isin(splits) & V.subset.isin(EVAL_SUBSETS)]
    V = smoke_subset(V, a.limit)                   # same videos as 62
    S = pd.read_pickle(Path(cfg["paths"]["work"]) / "statements_llm.pkl")
    gts = gt_all_patterns(S, V.video_id)
    syn = load_synonyms(Path("configs/rave_synonyms.yaml")) if Path("configs/rave_synonyms.yaml").exists() else {}
    raw_dir = work_dir(cfg, a.raw)
    a_min = cfg["measure"].get("min_object_area", 0.001)
    keys_seen, lines = {}, []
    stats = dict(videos=0, missing=0, tracks=0, judged=0, explainers=0, recheck_entries=0, D=0, A=0, R_like=0)
    per_subset = {s: dict(videos=0, D=0, A=0) for s in EVAL_SUBSETS}
    funnel = dict(gt=0, tracked_exact=0, tracked_syn=0, change_near=0, ambiguous=0, V1=0, V2=0, V1_change=0, V2_change=0)
    for r in V.itertuples():
        f = raw_dir / f"{r.video_id}.pkl.gz"
        if not f.exists():
            stats["missing"] += 1
            continue
        with gzip.open(f, "rb") as g:
            P = pickle.load(g)
        stats["videos"] += 1
        for k in RAW_KEYS:
            keys_seen[k] = keys_seen.get(k, 0) + int(k in P)
        for k in P:
            if k not in RAW_KEYS:
                keys_seen[f"extra:{k}"] = keys_seen.get(f"extra:{k}", 0) + 1
        fps, T = P["fps"], P["n_native"]
        tr = P["tracks"]
        stats["tracks"] += len(tr)
        stats["recheck_entries"] += len(P.get("recheck", {}) or {})
        jt = [t for t in tr if judged(t)]
        stats["judged"] += len(jt)
        stats["explainers"] += sum(t["prompt"] in EXPLAINERS for t in tr)
        per_subset[r.subset]["videos"] += 1
        changes = []                                     # (noun, kind, t_sec)
        alive = {}
        for t in jt:
            v = t["area"] >= a_min
            runs = present_runs(v)
            for i, (s, e) in enumerate(runs):
                if e < T:
                    stats["D"] += 1; per_subset[r.subset]["D"] += 1
                    changes.append((norm_noun(t["prompt"]), "V1", e / fps))
                if s > int(round(0.25 * fps)):
                    stats["A"] += 1; per_subset[r.subset]["A"] += 1
                    changes.append((norm_noun(t["prompt"]), "V2", s / fps))
            alive.setdefault(norm_noun(t["prompt"]), []).append(v)
        nouns = {norm_noun(t["prompt"]) for t in jt}
        groups = {syn.get(n, n) for n in nouns}
        for (t0, t1, pats, gnouns) in gts.get(r.video_id, []):
            funnel["gt"] += 1
            kind = "V1" if "V1" in pats else "V2"
            funnel[kind] += 1
            ex = (not gnouns) or bool(gnouns & nouns)
            sy = ex or bool({syn.get(n, n) for n in gnouns} & groups)
            funnel["tracked_exact"] += ex
            funnel["tracked_syn"] += sy
            near = any(((t0 - 0.5) <= tc <= (t1 + 0.5)) and (k == kind) and ((not gnouns) or n in gnouns or syn.get(n, n) in {syn.get(x, x) for x in gnouns}) for (n, k, tc) in changes)
            funnel["change_near"] += near
            funnel[f"{kind}_change"] += near
            tf = int(round(t0 * fps))
            amb = any(sum(v[min(tf, T - 1)] for v in alive.get(n, [])) >= 2 for n in gnouns if n in alive)
            funnel["ambiguous"] += amb
    lines.append(f"# Pilot audit ({a.split}, raw={a.raw})\n")
    lines.append(f"videos {stats['videos']} (raw missing {stats['missing']}); tracks {stats['tracks']} "
                 f"({stats['tracks'] / max(stats['videos'], 1):.1f}/video), judged {stats['judged']}, explainers {stats['explainers']}, "
                 f"recheck entries {stats['recheck_entries']} ({stats['recheck_entries'] / max(stats['videos'], 1):.1f}/video)\n")
    lines.append("## raw keys (videos having key)\n" + "\n".join(f"- {k}: {v}" for k, v in keys_seen.items()) +
                 "\n- DINO embeddings: NOT stored (only used at link time) -> identity context from embeddings needs GPU\n")
    lines.append("## candidate counts (track-level visibility changes, before features)\n| subset | videos | D | A |\n|---|---|---|---|\n" +
                 "\n".join(f"| {s} | {d['videos']} | {d['D']} | {d['A']} |" for s, d in per_subset.items()) + "\n")
    g = funnel
    lines.append("## event recall funnel (dev P with expert V1/V2 times)\n"
                 f"- GT events: {g['gt']} (V1 {g['V1']}, V2 {g['V2']})\n"
                 f"- noun among judged tracks: exact {g['tracked_exact']} ({100 * g['tracked_exact'] / max(g['gt'], 1):.1f}%), "
                 f"synonym {g['tracked_syn']} ({100 * g['tracked_syn'] / max(g['gt'], 1):.1f}%)\n"
                 f"- a visibility change of that noun of the right kind within +-0.5 s (candidate exists): {g['change_near']} "
                 f"({100 * g['change_near'] / max(g['gt'], 1):.1f}%); V1 {g['V1_change']}/{g['V1']}, V2 {g['V2_change']}/{g['V2']}\n"
                 f"- instance-ambiguous (>=2 same-noun tracks alive at the expert time): {g['ambiguous']} ({100 * g['ambiguous'] / max(g['gt'], 1):.1f}%)\n"
                 "- verification -> final detection: see 64 (not computed here)\n")
    out = work_dir(cfg, "pilot") / f"audit_{a.split}.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines)); print("wrote", out)


if __name__ == "__main__":
    main()
