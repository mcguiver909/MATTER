"""Pilot step 1-2: raw cache audit + event recall funnel (labels and tracks; no training).

  python scripts/61_pilot_audit.py $S [--raw raw] [--split dev] [--limit N] [--workers N]

Reports (stdout + <work>/pilot/audit_<split>.md) and one row per expert event (<work>/pilot/events_<split>.pkl, used by
68/70; no statement text):
  - raw keys present / absent (DINO embeddings are not stored: identity context from embeddings needs GPU)
  - per-video track counts, judged tracks, explainer tracks, re-segmentation budget use
  - six-stage funnel on dev P videos with expert V1/V2 times (stages 1-4 nested; 5 may exceed 4):
      1 expert events -> 2 noun among the SAM prompts -> 3 noun among the judged tracks -> 4 a visibility change of the
      same kind of that noun within +-0.5 s -> 5 the event got a violation candidate in 62 -> 6 positives per fold in 64
    (5 and 6 are "not run" when 62 / 64 outputs are absent)
  - the same by generator and by pattern (V1 / V2), why events are lost between 4 and 5
  - instance ambiguity: events whose noun has >=2 judged tracks alive at the expert time
  - candidate counts D/A per subset (upper bound of what the verifier will see)
"""
from __future__ import annotations
from functools import partial
from pathlib import Path

import pandas as pd

from _common import parser, setup, videos, smoke_subset, load_raw, pmap, EVAL_SUBSETS  # noqa: E402
from matter.config import work_dir  # noqa: E402
from matter.context import judged, gt_all_patterns, EXPLAINERS  # noqa: E402
from matter.measure.existence import present_runs  # noqa: E402
from matter.eval.rave import load_synonyms, norm_noun  # noqa: E402

RAW_KEYS = ["fps", "n_native", "points", "valid", "flows", "dense_idx", "frame_idx", "tracks", "geo_shape",
            "frame_shape", "prompts", "recheck", "timing"]


def covered_share(times, half: float, dur: float) -> float:
    """Share of [0, dur] within +-half of any of the times: the probability that a random time is 'near a change'."""
    tot, end = 0.0, 0.0
    for t in sorted(times):
        a, b = max(t - half, end), min(t + half, dur)
        if b > a:
            tot += b - a; end = b
    return tot / dur


def one_video(job, cfg, raw, syn):
    """(stats, raw keys, event rows) of one video; None if raw is missing."""
    vid, gts = job
    P = load_raw(cfg, raw, vid)
    if P is None:
        return None
    a_min = cfg["measure"].get("min_object_area", 0.001)
    fps, T, tr = P["fps"], P["n_native"], P["tracks"]
    jt = [t for t in tr if judged(t)]
    st = dict(tracks=len(tr), judged=len(jt), explainers=sum(t["prompt"] in EXPLAINERS for t in tr),
              recheck=len(P.get("recheck", {}) or {}), D=0, A=0)
    changes, alive = [], {}                              # (noun, kind, t_sec), noun -> visibility arrays
    for t in jt:
        v, n = t["area"] >= a_min, norm_noun(t["prompt"])
        for s, e in present_runs(v):
            if e < T:
                st["D"] += 1; changes.append((n, "V1", e / fps))
            if s > int(round(0.25 * fps)):
                st["A"] += 1; changes.append((n, "V2", s / fps))
        alive.setdefault(n, []).append(v)

    def grp(ns):
        return {syn.get(n, n) for n in ns}
    prompts = {norm_noun(x) for x in (P.get("prompts") or [])} | {norm_noun(t["prompt"]) for t in tr}
    rows = []
    for gi, (t0, t1, pats, gn) in enumerate(gts):
        kind = "V1" if "V1" in pats else "V2"
        near = [tc for (n, k, tc) in changes if k == kind and grp([n]) & grp(gn) and (t0 - 0.5) <= tc <= (t1 + 0.5)]
        anyn = [tc for (n, k, tc) in changes if k == kind and (t0 - 0.5) <= tc <= (t1 + 0.5)]
        tf = min(int(round(t0 * fps)), T - 1)
        allt = [tc for (n, k, tc) in changes if k == kind and grp([n]) & grp(gn)]
        rows.append(dict(video_id=vid, gt_idx=gi, t0=t0, t1=t1, kind=kind, both_kinds=len(pats) == 2, has_noun=bool(gn),
                         nouns=tuple(sorted(gn)), s2_prompt=bool(grp(gn) & grp(prompts)),
                         s3_track=bool(grp(gn) & grp(alive)), s4_change=bool(near), chance4=covered_share(allt, 0.5 + (t1 - t0) / 2, T / fps), other_noun_change=bool(anyn) and not near,
                         n_alive=sum(bool(v[tf]) for n, vs in alive.items() if grp([n]) & grp(gn) for v in vs)))
    return st, list(P), rows


def main():
    p = parser("pilot audit")
    p.add_argument("--raw", default="raw")
    p.add_argument("--split", default="dev")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    a, cfg = setup(p)
    V = videos(cfg)
    splits = ["train", "val"] if a.split == "dev" else [a.split]
    assert "test" not in splits
    V = V[V.split.isin(splits) & V.subset.isin(EVAL_SUBSETS)]
    V = smoke_subset(V, a.limit)                   # same videos as 62
    S = pd.read_pickle(Path(cfg["paths"]["work"]) / "statements_llm.pkl")
    gts = gt_all_patterns(S, V.video_id)
    syn = load_synonyms(Path("configs/rave_synonyms.yaml")) if Path("configs/rave_synonyms.yaml").exists() else {}
    pd_ = work_dir(cfg, "pilot")
    info = V.set_index("video_id")
    n_ev = {v: len(g) for v, g in gts.items()}
    keys_seen, rows, missing, failed = {}, [], [], []
    tot = dict(videos=0, tracks=0, judged=0, explainers=0, recheck=0)
    per = {s: dict(videos=0, D=0, A=0) for s in EVAL_SUBSETS}
    jobs = [(v, gts.get(v, [])) for v in V.video_id]
    for (vid, _), res, err in pmap(partial(one_video, cfg=cfg, raw=a.raw, syn=syn), jobs, a.workers):
        if err or res is None:
            (failed if err else missing).append(vid)
            if err:
                print(f"FAILED {vid}\n{err}", flush=True)
            continue
        st, keys, rw = res
        tot["videos"] += 1
        for k in ("tracks", "judged", "explainers", "recheck"):
            tot[k] += st[k]
        d = per[info.subset[vid]]
        d["videos"] += 1; d["D"] += st["D"]; d["A"] += st["A"]
        for k in keys:
            keys_seen[k] = keys_seen.get(k, 0) + 1
        rows += rw
    E = pd.DataFrame(rows)
    E["model"], E["scene"] = E.video_id.map(info.model), E.video_id.map(info.scene)
    # stages are nested: synonym groups make 3 imply 2; keep the product explicit
    E["s3_track"] &= E.s2_prompt; E["s4_change"] &= E.s3_track
    cf = pd_ / f"candidates_{a.split}.pkl"
    has5 = cf.exists()
    if has5:
        C = pd.read_pickle(cf)
        got = set(map(tuple, C.loc[C.label == "violation", ["video_id", "gt_idx"]].itertuples(index=False)))
        E["s5_candidate"] = [(v, g) in got for v, g in zip(E.video_id, E.gt_idx)]
        seen62 = set(C.video_id)
    E.to_pickle(pd_ / f"events_{a.split}.pkl")
    n = len(E)

    def pc(x, d=None):
        d = n if d is None else d
        return f"{int(x)} ({100 * x / max(d, 1):.1f}%)"
    vn = max(tot["videos"], 1)
    L = [f"# Pilot audit ({a.split}, raw={a.raw})", "",
         f"videos {tot['videos']} (raw missing {len(missing)}, failed {len(failed)}; expert events in them, not in the funnel: "
         f"{sum(n_ev.get(v, 0) for v in missing + failed)}); tracks {tot['tracks']} ({tot['tracks'] / vn:.1f}/video), judged {tot['judged']}, "
         f"explainers {tot['explainers']}, recheck entries {tot['recheck']} ({tot['recheck'] / vn:.1f}/video)", "",
         "## raw keys (videos having key)"] + [f"- {k}: {v}" for k, v in keys_seen.items()] + \
        [f"- {k}: 0 (absent)" for k in RAW_KEYS if k not in keys_seen] + \
        ["- DINO embeddings: NOT stored (only used at link time) -> identity context from embeddings needs GPU", "",
         "## candidate counts (track-level visibility changes, before features)", "| subset | videos | D | A |", "|---|---|---|---|"] + \
        [f"| {s} | {d['videos']} | {d['D']} | {d['A']} |" for s, d in per.items()]
    stages = [("2 noun among SAM prompts", "s2_prompt"), ("3 noun among judged tracks", "s3_track"),
              ("4 same-kind visibility change within +-0.5 s", "s4_change")] + ([("5 violation candidate in 62", "s5_candidate")] if has5 else [])
    v1, v2 = E[E.kind == "V1"], E[E.kind == "V2"]
    L += ["", "## six-stage recall funnel (dev P, expert V1/V2 events)", "| stage | all | V1 | V2 |", "|---|---|---|---|",
          f"| 1 expert events | {n} | {len(v1)} | {len(v2)} |"]
    for name, c in stages:
        L.append(f"| {name} | {pc(E[c].sum())} | {pc(v1[c].sum(), len(v1))} | {pc(v2[c].sum(), len(v2))} |")
    if not has5:
        L.append("| 5 violation candidate in 62 | not run | | |")
    mf = pd_ / "results" / "models.csv"
    if mf.exists() and has5:
        M = pd.read_csv(mf); M = M[(M.model == "supervised") & (M.seed == M.seed.min())]
        L.append("| 6 positives per fold in 64 (train/val) | " + ", ".join(f"f{int(r.fold)} {int(r.n_viol_train)}/{int(r.n_viol_val)}" for r in M.itertuples()) + " | | |")
        if int(M.n_viol_val.sum()) != int(E.s5_candidate.sum()):
            L.append(f"\n(64 was run on a different candidate table: its val positives sum to {int(M.n_viol_val.sum())})")
    else:
        L.append("| 6 positives per fold in 64 | not run | | |")
    e3 = E[E.s3_track]
    L += ["", f"- CHANCE level of stage 4: a random time instead of the expert time would lie within +-0.5 s of a same-kind change of the same "
              f"noun for {100 * e3.chance4.mean():.1f}% of the {len(e3)} tracked events; observed {100 * e3.s4_change.mean():.1f}%",
          f"- events without an extracted noun (cannot pass stage 2): {pc((~E.has_noun).sum())}",
          f"- instance-ambiguous (>=2 same-noun tracks alive at the expert time): {pc((E.n_alive >= 2).sum())}",
          f"- no change of the expert noun, but another judged noun changes in the window: {pc(E.other_noun_change.sum())}",
          f"- noun tracked but no visibility change (stage 3 - 4, input of 68): {pc((E.s3_track & ~E.s4_change).sum())}; "
          f"of these the noun has >=1 track alive at the expert time: {int((E.s3_track & ~E.s4_change & (E.n_alive > 0)).sum())}"]
    if has5:
        lost = E[E.s4_change & ~E.s5_candidate]
        dup = 0
        for r in lost.itertuples():                      # the representative candidate already belongs to another event
            o = E[(E.video_id == r.video_id) & (E.gt_idx != r.gt_idx) & E.s5_candidate & (E.kind == r.kind)]
            dup += bool(((o.t0 - r.t0).abs() <= 1.0).any())
        extra = E[E.s5_candidate & ~E.s4_change]
        L.append(f"- in 5 but not in 4: {len(extra)} (62 also matches R candidates by their confirmation time, and events with both V1 and V2 "
                 f"match either kind; both-kind events among them: {int(extra.both_kinds.sum())})")
        L.append(f"- lost between 4 and 5: {len(lost)}; of these {dup} have another expert event of the same kind within 1 s that owns the "
                 f"candidate (one candidate = one event), {int((~lost.video_id.isin(seen62)).sum())} are in videos absent from the 62 table")
    for title, key in (("generator", "model"), ("generator x pattern", ["model", "kind"])):
        L += ["", f"## funnel by {title}", "| " + title + " | events | " + " | ".join(x for x, _ in stages) + " |", "|---|---|" + "---|" * len(stages)]
        for g, d in E.groupby(key):
            g = " / ".join(g) if isinstance(g, tuple) else g
            L.append(f"| {g} | {len(d)} | " + " | ".join(pc(d[c].sum(), len(d)) for _, c in stages) + " |")
    out = pd_ / f"audit_{a.split}.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L)); print("wrote", out)


if __name__ == "__main__":
    main()
