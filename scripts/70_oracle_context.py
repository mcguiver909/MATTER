"""GT-time-conditioned verification table (T09): context vectors at (track, time) pairs that do NOT depend on the
automatic candidate generator.

  python scripts/70_oracle_context.py $S --split dev [--raw raw] [--workers N] [--limit N] [--seed 0]

Rows (all through matter.context.context_at: same function, same windows):
  violation  one per expert V1/V2 event of a P video whose noun (synonym group) has a judged track: the track visible at
             t* (else the one whose reference frame is nearest to t*; ties -> lowest track index, never the largest or
             the best-looking one). V1 -> direction 'vanish', V2 -> 'appear' (events with both: vanish). Events that map
             to the same (track, frame, direction) are merged, so a positive is never duplicated.
  cn_hard    CN videos, every D / A visibility transition of a judged track (the definition of 62). Core control.
  cn_easy    CN videos, one random visible time per judged track. Easy control, reported apart.
  p_weak     the track of a violation at a random visible time >= 2 s from every expert time of that video. WEAK
             negative (nobody verified it), reported apart.
  cn_change  CN videos, no visibility change within +-0.5 s: the control of the violations WITHOUT a transition (stratum N).
             Times are drawn from the relative times of those violations, the track with the same pick_track rule; rows are
             sampled so that generator x direction x area_ratio_post_pre bin x box_jump bin has the counts of the stratum-N
             violations (3 per violation where the cell has enough; at most 3 per (video, noun), >= 1 s apart). The same
             rows enter both tables. These two features are therefore uninformative in stratum N BY CONSTRUCTION.
cn_hard and cn_easy are sampled so that their generator x direction mix equals that of the violations (at most 5 per
violation): neither the generator nor the direction can separate the classes.
--matched (controlled version, writes oracle_matched_<split>.pkl; needs the base table, whose violations it reuses). The base
controls differ from the violations in how the pair was chosen, which alone separates the classes (71). Here CN pairs are
chosen the way an expert pair is:
  cn_easy    (video, noun) with a time drawn from the relative times (t* / duration) of the violations, then the SAME
             pick_track rule; one row per (video, noun), not per track (crowded nouns are not over-represented; the
             object may be absent at t*, as for violations)
  cn_hard    one random transition per (video, noun, direction), its time shifted by an offset drawn from the violations
             that have a transition within 0.5 s (expert times miss the visible change, cn_hard times hit it exactly)
Expert information in a row: the choice of (track, t*, direction). Those columns are listed in 64 LABEL_COLS and are
never model inputs. This evaluation still depends on detection/tracking (a judged track must exist): it is not the
true-oracle evaluation.
Writes <work>/pilot/oracle_<split>.pkl and oracle_<split>_counts.json. Test is refused.
"""
from __future__ import annotations
import json
import time
import zlib
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from _common import parser, setup, videos, smoke_subset, load_raw, pmap, EVAL_SUBSETS  # noqa: E402
from matter.config import work_dir  # noqa: E402
from matter.context import (_prepare, candidates_and_context, context_at, cause_label, gt_all_patterns, judged,  # noqa: E402
                            ORACLE_FEATURES)
from matter.context import visibility_at  # noqa: E402
from matter.eval.rave import load_synonyms, norm_noun  # noqa: E402

MAX_PER_POS = 5
WEAK_GAP_S = 2.0
CHANGE_PER_POS, CHANGE_DRAWS, CHANGE_PER_KEY, CHANGE_GAP_S = 3, 24, 3, 1.0


def _grp(ns, syn):
    return {syn.get(n, n) for n in ns}


def pick_track(E, gnouns, t: int, direction: str, syn: dict):
    """(track index, number of judged same-noun tracks) for an expert event; (None, 0) if the noun is not tracked."""
    ks = [k for k, tr in enumerate(E.tracks) if judged(tr) and _grp([norm_noun(tr["prompt"])], syn) & _grp(gnouns, syn)]
    best = None
    for k in ks:
        idx = np.where(E.vis[k])[0]
        if not len(idx):
            continue
        side = idx[idx <= t] if direction == "vanish" else idx[idx >= t]
        key = (0, int(np.abs(side - t).min())) if len(side) else (1, int(np.abs(idx - t).min()))
        if best is None or key < best[0]:
            best = (key, k)
    return (best[1] if best else None), len(ks)


def one_video(job, cfg, raw, syn, seed, emp=None):
    vid, subset, gts = job
    P = load_raw(cfg, raw, vid)
    if P is None:
        return None
    E = _prepare(P, cfg)
    if E is None:
        return []
    rng = np.random.default_rng([seed, zlib.crc32(str(vid).encode())])
    fps, rows = E.fps, []

    def add(k, t_s, direction, **kw):
        tr = P["tracks"][k]
        rows.append(dict(video_id=vid, track=k, prompt=tr["prompt"], obj_id=tr["obj_id"], t=t_s, t_c=t_s, t_v=t_s, direction=direction,
                         t_native=t_s * fps, duration_s=E.T / fps, prompt_norm=norm_noun(tr["prompt"]), **kw, **context_at(P, cfg, k, t_s, direction, E=E)))
    if subset == "P":
        seen = set()
        for gi, (t0, t1, pats, gn) in enumerate(gts):
            d = "vanish" if "V1" in pats else "appear"
            f0 = int(np.clip(round(t0 * fps), 0, E.T - 1))
            k, n = pick_track(E, gn, f0, d, syn)
            if k is None or (k, f0, d) in seen:
                continue
            seen.add((k, f0, d))
            kw = dict(gt_idx=gi, gt_t0=t0, gt_t1=t1, gt_n_tracks=n, ambiguous=float(n >= 2), cause="")
            add(k, f0 / fps, d, label="violation", neg_type="", **kw)
            fr = np.where(E.vis[k])[0] / fps
            fr = fr[[all(x < a - WEAK_GAP_S or x > b + WEAK_GAP_S for a, b, _, _ in gts) for x in fr]] if len(fr) else fr
            if len(fr):
                add(k, float(rng.choice(fr)), d, label="normal", neg_type="p_weak", **{**kw, "gt_idx": -1})
    elif subset == "CN":
        na = dict(gt_idx=-1, gt_t0=np.nan, gt_t1=np.nan, gt_n_tracks=0, ambiguous=0.0, label="normal")
        hard = []
        for c in candidates_and_context(P, cfg):
            if c["kind"] in ("D", "A"):
                hard.append(c)
        if emp is not None:
            pick = {}
            for i in rng.permutation(len(hard)):
                pick.setdefault((norm_noun(hard[i]["prompt"]), hard[i]["kind"]), hard[i])
            hard = list(pick.values())
        for c in hard:
            t_c = c["t"]
            if emp is not None:
                t_c = float(np.clip(round((t_c - rng.choice(emp["offset"])) * fps), 0, E.T - 1)) / fps
            add(c["track"], t_c, "vanish" if c["kind"] == "D" else "appear", neg_type="cn_hard", cause=cause_label(c), **na)
        if emp is not None:
            for noun in sorted({norm_noun(tr["prompt"]) for tr in P["tracks"] if judged(tr)}):
                f = int(np.clip(round(rng.choice(emp["rel_t"]) * E.T), 0, E.T - 1))
                for d in ("vanish", "appear"):
                    k, n = pick_track(E, {noun}, f, d, syn)
                    if k is not None:
                        add(k, f / fps, d, neg_type="cn_easy", cause="", noun_key=noun, **{**na, "gt_n_tracks": n, "ambiguous": float(n >= 2)})
            return rows
        for k, tr in enumerate(P["tracks"]):
            fr = np.where(E.vis[k])[0]
            if judged(tr) and len(fr):
                t = int(rng.choice(fr)) / fps
                for d in ("vanish", "appear"):           # one of the two is kept by the direction-matched sampling
                    add(k, t, d, neg_type="cn_easy", cause="", noun_key=str(k), **na)
    return rows


def matched_sample(neg: pd.DataFrame, pos: pd.DataFrame, seed: int, unique=None) -> tuple[pd.DataFrame, float]:
    """Sample neg with the generator x direction proportions of pos; rows per positive r = min(5, the scarcest cell)."""
    cells = pos.groupby(["model", "direction"]).size()
    neg = neg.sample(frac=1, random_state=seed)
    if unique is not None:                               # at most one row per key: split the keys over the directions
        share = pos.direction.eq("vanish").groupby(pos.model).mean()
        keys = neg[unique + ["model"]].drop_duplicates(unique).copy()
        keys["_d"] = ""
        for m, g in keys.groupby("model"):
            n_v = int(round(share.get(m, 0.5) * len(g)))
            keys.loc[g.index, "_d"] = ["vanish"] * n_v + ["appear"] * (len(g) - n_v)
        neg = neg.merge(keys[unique + ["_d"]], on=unique)
        neg = neg[neg.direction == neg._d].drop(columns="_d")
    have = neg.groupby(["model", "direction"]).size().reindex(cells.index, fill_value=0)
    r = float(min(MAX_PER_POS, (have / cells).min()))
    out = [g.head(int(np.floor(r * cells[key]))) for key, g in neg.groupby(["model", "direction"]) if key in cells.index]
    return pd.concat(out) if out else neg.iloc[0:0], r


def change_pool(job, cfg, raw, syn, seed, rel_t):
    """Candidate (noun, time, direction) pairs of one CN video without a visibility change within +-0.5 s."""
    vid = job[0]
    P = load_raw(cfg, raw, vid)
    E = _prepare(P, cfg) if P is not None else None
    if E is None:
        return []
    rng = np.random.default_rng([seed + 1, zlib.crc32(str(vid).encode())])
    out = []
    for noun in sorted({norm_noun(tr["prompt"]) for tr in P["tracks"] if judged(tr)}):
        for f in sorted({int(np.clip(round(r * E.T), 0, E.T - 1)) for r in rng.choice(rel_t, CHANGE_DRAWS)}):
            for d in ("vanish", "appear"):
                k, n = pick_track(E, {noun}, f, d, syn)
                if k is None or not (E.vis[k][:f + 1] if d == "vanish" else E.vis[k][f:]).any():     # no reference frame
                    continue
                v = visibility_at(E, k, f)
                if v["transition_within_0_5s"] == 0:
                    out.append(dict(video_id=vid, noun_key=noun, track=k, gt_n_tracks=n, f=f, t=f / E.fps, direction=d,
                                    **{c: v[c] for c in ("area_ratio_post_pre", "area_missing", "box_jump", "box_missing")}))
    return out


def change_cells(d: pd.DataFrame, ref: pd.DataFrame) -> pd.Series:
    """Stratum label: generator | direction | area-ratio bin | box-jump bin; edges from ref (the stratum-N violations)."""
    e = np.quantile(ref.loc[ref.area_missing == 0, "area_ratio_post_pre"], [0.1, 0.25, 0.75, 0.9])
    j = ref.loc[(ref.box_missing == 0) & (ref.box_jump > 1e-6), "box_jump"]
    je = [1e-6] + ([float(j.median())] if len(j) else [])
    a = np.where(d.area_missing == 1, -1, np.searchsorted(e, d.area_ratio_post_pre))
    b = np.where(d.box_missing == 1, -1, np.searchsorted(je, d.box_jump))
    return d.model.astype(str) + "|" + d.direction + "|a" + pd.Series(a, d.index).astype(str) + "|b" + pd.Series(b, d.index).astype(str)


def sample_change(pool: pd.DataFrame, pos: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, int]:
    """Up to CHANGE_PER_POS controls per violation in every cell; scarcest cells first. Returns (rows, shortfall)."""
    pool = pool.assign(cell=change_cells(pool, pos)).sample(frac=1, random_state=seed)
    want = change_cells(pos, pos).value_counts() * CHANGE_PER_POS
    have = pool.cell.value_counts().reindex(want.index, fill_value=0)
    by, used, out, short = dict(tuple(pool.groupby("cell"))), {}, [], 0
    for c in (have / want).sort_values(kind="stable").index:
        n = 0
        for r in (by[c].itertuples() if c in by else ()):
            if n == want[c]:
                break
            u = used.setdefault((r.video_id, r.noun_key), [])
            if len(u) < CHANGE_PER_KEY and all(abs(r.t - x) >= CHANGE_GAP_S for x in u):
                u.append(r.t); out.append(r.Index); n += 1
        short += int(want[c] - n)
    return pool.loc[out], short


def change_rows(job, cfg, raw):
    """Full context rows of the selected cn_change pairs of one video."""
    vid, sel = job
    P = load_raw(cfg, raw, vid)
    E = _prepare(P, cfg)
    rows = []
    for r in sel:
        tr, t = P["tracks"][r["track"]], r["f"] / E.fps
        rows.append(dict(video_id=vid, track=r["track"], prompt=tr["prompt"], obj_id=tr["obj_id"], t=t, t_c=t, t_v=t, direction=r["direction"],
                         t_native=float(r["f"]), duration_s=E.T / E.fps, prompt_norm=norm_noun(tr["prompt"]), neg_type="cn_change", cause="",
                         noun_key=r["noun_key"], gt_idx=-1, gt_t0=np.nan, gt_t1=np.nan, gt_n_tracks=r["gt_n_tracks"],
                         ambiguous=float(r["gt_n_tracks"] >= 2), label="normal", **context_at(P, cfg, r["track"], t, r["direction"], E=E)))
    return rows


def main():
    p = parser("pilot: GT-time-conditioned context table")
    p.add_argument("--split", default="dev", choices=["train", "val", "dev"])
    p.add_argument("--raw", default="raw")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--matched", action="store_true")
    a, cfg = setup(p)
    name, emp = "oracle", None
    if a.matched:
        B = pd.read_pickle(work_dir(cfg, "pilot") / f"oracle_{a.split}.pkl")
        B = B[(B.label == "violation") & (B.ref_missing == 0)]
        emp = dict(offset=B.loc[B.transition_within_0_5s == 1, "transition_offset_s"].to_numpy(float), rel_t=(B.t / B.duration_s).to_numpy(float))
        name = "oracle_matched"
        print(f"matched controls: {len(emp['offset'])} offsets, quantiles", np.round(np.quantile(emp["offset"], [0, .25, .5, .75, 1]), 3),
              "; relative times", np.round(np.quantile(emp["rel_t"], [0, .25, .5, .75, 1]), 3))
    V = videos(cfg)
    V = V[V.split.isin(["train", "val"] if a.split == "dev" else [a.split]) & V.subset.isin(EVAL_SUBSETS)].copy()
    assert not (V.split == "test").any()
    V = smoke_subset(V, a.limit)
    V = V[V.subset.isin(["P", "CN"])]
    S = pd.read_pickle(Path(cfg["paths"]["work"]) / "statements_llm.pkl")
    gts = gt_all_patterns(S, V.video_id)
    syn = load_synonyms(Path("configs/rave_synonyms.yaml")) if Path("configs/rave_synonyms.yaml").exists() else {}
    jobs = [(r.video_id, r.subset, gts.get(r.video_id, [])) for r in V.itertuples() if r.subset == "CN" or r.video_id in gts]
    rows, missing, failed, t0 = [], [], [], time.time()
    for (vid, _, _), res, err in pmap(partial(one_video, cfg=cfg, raw=a.raw, syn=syn, seed=a.seed, emp=emp), jobs, a.workers):
        if err:
            failed.append(vid); print(f"FAILED {vid}\n{err}", flush=True)
        elif res is None:
            missing.append(vid)
        else:
            rows += res
    df = pd.DataFrame(rows)
    info = V.set_index("video_id")
    for c in ("scene", "split", "subset", "model"):
        df[c] = df.video_id.map(info[c])
    df["prompt_group"] = df.prompt_norm.map(lambda n: syn.get(n, n))
    pos, weak = df[df.label == "violation"], df[df.neg_type == "p_weak"]
    use = pos[pos.ref_missing == 0]
    hard, r_h = matched_sample(df[(df.neg_type == "cn_hard") & (df.ref_missing == 0)], use, a.seed)
    easy, r_e = matched_sample(df[(df.neg_type == "cn_easy") & (df.ref_missing == 0)], use, a.seed, unique=["video_id", "noun_key"])
    useN = use[use.transition_within_0_5s == 0]
    cn_jobs, pool = [j for j in jobs if j[1] == "CN"], []
    for (vid, _, _), res, err in pmap(partial(change_pool, cfg=cfg, raw=a.raw, syn=syn, seed=a.seed, rel_t=(useN.t / useN.duration_s).to_numpy(float)), cn_jobs, a.workers):
        if err:
            failed.append(vid); print(f"FAILED {vid}\n{err}", flush=True)
        else:
            pool += res
    pool = pd.DataFrame(pool); pool["model"] = pool.video_id.map(info["model"])
    sel, short = sample_change(pool, useN, a.seed)
    chg = []
    for (vid, _), res, err in pmap(partial(change_rows, cfg=cfg, raw=a.raw), [(v, g.to_dict("records")) for v, g in sel.groupby("video_id")], a.workers):
        if err:
            failed.append(vid); print(f"FAILED {vid}\n{err}", flush=True)
        else:
            chg += res
    chg = pd.DataFrame(chg)
    for c in ("scene", "split", "subset", "model"):
        chg[c] = chg.video_id.map(info[c])
    chg["prompt_group"] = chg.prompt_norm.map(lambda n: syn.get(n, n))
    assert (chg.transition_within_0_5s == 0).all()
    n_ref = int(chg.ref_missing.sum()); chg = chg[chg.ref_missing == 0]
    out = pd.concat([pos, hard, easy, chg, weak]).sort_values(["video_id", "track", "t", "label"]).reset_index(drop=True)
    out.insert(0, "row_id", np.arange(len(out)))
    out["kind"] = np.where(out.direction == "vanish", "D", "A")      # bookkeeping; 64 replaces it by one constant
    assert np.isfinite(out.loc[out.ref_missing == 0, ORACLE_FEATURES].to_numpy(float)).all()
    f = work_dir(cfg, "pilot") / f"{name}_{a.split}.pkl"
    out.to_pickle(f)
    ev = sum(len(g) for g in gts.values())
    cnt = dict(expert_events=ev, violations=len(pos), violations_ref_missing=int(pos.ref_missing.sum()), violations_ambiguous=int(pos.ambiguous.sum()),
               available=dict(cn_hard=int((df.neg_type == "cn_hard").sum()), cn_easy=int((df.neg_type == "cn_easy").sum() // 2)),
               kept=dict(cn_hard=len(hard), cn_easy=len(easy), cn_change=len(chg), p_weak=len(weak)), per_positive=dict(cn_hard=r_h, cn_easy=r_e),
               cn_change=dict(stratum_N_violations=len(useN), pool=len(pool), shortfall=short, dropped_ref_missing=n_ref, per_violation=len(chg) / max(len(useN), 1)),
               scenes=dict(cn_change=int(chg.scene.nunique()), violation=int(pos.scene.nunique()), cn_hard=int(hard.scene.nunique()), cn_easy=int(easy.scene.nunique())),
               raw_missing=missing, failed=failed, seconds=time.time() - t0, seed=a.seed)
    f.with_name(f"{name}_{a.split}_counts.json").write_text(json.dumps(cnt, indent=1))
    print(json.dumps({k: v for k, v in cnt.items() if k != "raw_missing"}, indent=1))
    print("available cn_hard by generator x direction:\n", df[df.neg_type == "cn_hard"].groupby(["model", "direction"]).size().unstack(fill_value=0))
    print("violations by generator x direction:\n", pos.groupby(["model", "direction"]).size().unstack(fill_value=0))
    print("wrote", f)


if __name__ == "__main__":
    main()
