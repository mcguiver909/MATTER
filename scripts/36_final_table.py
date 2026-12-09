"""Final rule comparison (prereg §17, 12/09): R-pvb, the registered R-full (v1) and R-exist on the corrected existence
check (v1b), on the same videos, with the evaluable share and paired scene-bootstrap intervals; plus the val
adoption decision and how often the interaction rules were active.

  python scripts/36_final_table.py $S                         # val: table + adoption (R-exist v1b vs R-full v1)
  python scripts/36_final_table.py $S --split test            # after both freezes: the table for the paper
Reads <v1>/results/rule_scores.pkl and <v1b>/results/rule_scores.pkl; writes <v1b>/results/final_table_<split>.csv
(and final_adoption.csv on val)."""
from __future__ import annotations
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from _common import parser, setup, videos, load_all_series, EVAL_SUBSETS
from matter.eval.metrics import auroc, unknown_as_zero, scene_bootstrap

TASKS = {"E1 P vs CN": ("P", "CN"), "E2 P vs HN": ("P", "HN"), "E3 P vs HN+CN": ("P", "HN", "CN")}
REF = "R-full (v1)"


def load_scores(work: Path, ids, picks: dict) -> dict:
    R = pd.read_pickle(work / "results" / "rule_scores.pkl")
    out = {}
    for model, label in picks.items():
        g = R[R.model == model].set_index("video_id")
        if len(g):
            out[label] = g.score.reindex(ids).to_numpy(float)
    return out


def table(sub, scenes, raw: dict, n_boot: int) -> pd.DataFrame:
    rows = []
    for task, keep in TASKS.items():
        sel = np.isin(sub, keep)
        y = (sub[sel] == "P").astype(int)
        S = {k: unknown_as_zero(v[sel]) for k, v in raw.items()}
        res, diffs = scene_bootstrap(auroc, y, S, scenes[sel], n_boot=n_boot)
        for k, v in raw.items():
            ev = np.isfinite(v[sel])
            row = dict(task=task, model=k, n=int(sel.sum()), AUROC=res[k]["est"], lo=res[k]["lo"], hi=res[k]["hi"],
                       evaluable=float(ev.mean()),
                       AUROC_evaluable=auroc(y[ev], v[sel][ev]) if 0 < y[ev].sum() < ev.sum() else np.nan)
            if k != REF and (REF, k) in diffs:
                d = diffs[(REF, k)]                               # REF - k -> report k - REF
                row.update(delta_vs_R_full=-d["est"], delta_lo=-d["hi"], delta_hi=-d["lo"])
            elif k != REF and (k, REF) in diffs:
                d = diffs[(k, REF)]
                row.update(delta_vs_R_full=d["est"], delta_lo=d["lo"], delta_hi=d["hi"])
            rows.append(row)
    return pd.DataFrame(rows)


def relation_counts(cfg, ids) -> pd.DataFrame:
    """How often the interaction rules could act: videos with at least one detected relation, by kind."""
    data = load_all_series(cfg, ids)
    c = Counter()
    for v, d in data.items():
        kinds = {r.kind for s in d["objs"] for r in s.rels}
        c.update(kinds)
        c["any relation"] += bool(kinds)
    return pd.DataFrame([dict(kind=k, videos=n, of=len(data)) for k, n in sorted(c.items())])


def existence_funnel(cfg, work: Path, ids) -> pd.DataFrame:
    """Per candidate kind: candidates -> verified, and why the rest were held (v1b stores the reasons;
    count_up / count_down come from collective counts and are not touched by v1b)."""
    import copy
    c2 = copy.deepcopy(cfg)
    c2["paths"]["work"] = str(work)
    data = load_all_series(c2, ids)
    reasons, disc = Counter(), Counter()
    for d in data.values():
        reasons.update(d["stats"].get("exist_reasons", {}))
        for s in d["objs"]:
            for x in s.disc:
                disc[(x.kind, "verified" if x.verified else "held")] += 1
    rows = [dict(source=str(work), kind=k.split(":")[0], status=k.split(":")[1], n=n) for k, n in sorted(reasons.items())]
    rows += [dict(source=str(work), kind=k, status=f"series: {st}", n=n) for (k, st), n in sorted(disc.items())]
    return pd.DataFrame(rows, columns=["source", "kind", "status", "n"])


def v2_kept(v1: Path, v1b: Path, ids, sub) -> pd.DataFrame:
    """Videos with a trusted V2 (and V1) under R-full v1: how many still have one under R-exist v1b, by group."""
    import pickle
    from matter.engine.core import trusted
    a = pickle.load(open(v1 / "results" / "rule_events.pkl", "rb"))
    b = pickle.load(open(v1b / "results" / "rule_events.pkl", "rb"))
    ta, tb = a["chosen"]["R-full"]["tau_c"], b["chosen"]["R-exist"]["tau_c"]
    rows = []
    for pat in ("V1", "V2"):
        for g in ("P", "HN", "CN"):
            vs = [v for v, x in zip(ids, sub) if x == g]
            had = {v for v in vs if any(e.pattern == pat for e in trusted(a["events"]["R-full"].get(v, []), ta))}
            has = {v for v in vs if any(e.pattern == pat for e in trusted(b["events"]["R-exist"].get(v, []), tb))}
            rows.append(dict(pattern=pat, group=g, v1_videos=len(had), kept=len(had & has), dropped=len(had - has),
                             new_in_v1b=len(has - had)))
    return pd.DataFrame(rows)


def main():
    p = parser(__doc__)
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--v1", default="work")
    p.add_argument("--v1b", default="work_v1b")
    a, cfg = setup(p)
    v1, v1b = Path(a.v1), Path(a.v1b)
    if a.split == "test" and not (any((v1 / "results").glob("frozen_*")) and any((v1b / "results").glob("frozen_*"))):
        raise SystemExit("test is read after both freezes only (prereg §17)")
    V = videos(cfg)
    V = V[V.subset.isin(EVAL_SUBSETS) & (V.split == a.split)]
    r1 = pd.read_pickle(v1 / "results" / "rule_scores.pkl")
    r2 = pd.read_pickle(v1b / "results" / "rule_scores.pkl")
    V = V[V.video_id.isin(set(r1.video_id) & set(r2.video_id))]          # the same videos for every row
    ids, sub, scenes = V.video_id.to_numpy(), V.subset.to_numpy(), V.scene.to_numpy()
    raw = load_scores(v1, ids, {"R-pvb": "R-pvb", "R-agn": "R-agn (v1)", "R-full": REF})
    raw |= load_scores(v1b, ids, {"R-full": "R-full (v1b)", "R-exist": "R-exist (v1b)"})
    n_boot = int(cfg.get("eval", {}).get("bootstrap", 2000))
    T = table(sub, scenes, raw, n_boot)
    out = v1b / "results"
    T.to_csv(out / f"final_table_{a.split}.csv", index=False)
    with pd.option_context("display.width", 200):
        print(f"{a.split}: {len(ids)} videos in both runs")
        print(T.round(3).to_string(index=False))
    if a.split == "val":
        e3 = T[T.task == "E3 P vs HN+CN"].set_index("model")
        ref, cand = float(e3.loc[REF, "AUROC"]), float(e3.loc["R-exist (v1b)", "AUROC"])
        dec = "R-exist (v1b) final" if cand >= ref else "R-full (v1) stays final, R-exist (v1b) supplementary"
        pd.DataFrame([dict(ref=REF, ref_val_E3=ref, candidate="R-exist (v1b)", cand_val_E3=cand, decision=dec)]).to_csv(
            out / "final_adoption.csv", index=False)
        print(f"\nadoption (prereg §17): R-exist (v1b) {cand:.4f} vs R-full (v1) {ref:.4f} -> {dec}")
        both = np.isfinite(raw[REF]) & np.isfinite(raw["R-exist (v1b)"])
        sel = both & np.isin(sub, TASKS["E3 P vs HN+CN"])
        y = (sub[sel] == "P").astype(int)
        print(f"\npaired, videos judged by both R-full (v1) and R-exist (v1b): n={int(sel.sum())} "
              f"(P {int(y.sum())}); R-full {auroc(y, raw[REF][sel]):.3f}  R-exist {auroc(y, raw['R-exist (v1b)'][sel]):.3f}"
              f"  | judged only by v1: {int((np.isfinite(raw[REF]) & ~both).sum())}, only by v1b: "
              f"{int((np.isfinite(raw['R-exist (v1b)']) & ~both).sum())}")
        K = v2_kept(v1, v1b, ids, sub)
        K.to_csv(out / "v1_v2_kept_val.csv", index=False)
        print("\ntrusted V1 / V2 videos under R-full (v1): kept / dropped under R-exist (v1b), by group:")
        print(K.to_string(index=False))
        F = pd.concat([existence_funnel(cfg, v1, list(ids)), existence_funnel(cfg, v1b, list(ids))])
        F.to_csv(out / "existence_funnel_val.csv", index=False)
        print("\nexistence candidates (val): reasons (v1b only) and verified / held in the stored series:")
        print(F.pivot_table(index=["kind", "status"], columns="source", values="n", aggfunc="sum", fill_value=0).to_string()
              if len(F) else "  (no existence candidates in these series)")
        RC = relation_counts(cfg, ids)
        RC.to_csv(out / "relation_counts_val.csv", index=False)
        print("\ninteraction relations detected (videos, val):")
        print(RC.to_string(index=False))


if __name__ == "__main__":
    main()
