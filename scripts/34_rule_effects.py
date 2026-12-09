"""Which rule helps, which does not (prereg §16, exploratory, 12/09).

Five views, each on E1 (P vs CN), E2 (P vs HN: violations only) and E3 (P vs HN+CN), with paired scene-bootstrap
intervals of the difference to the reference:
  ladder        R-agn -> R-mat-obs -> R-mat -> R-full (one factor added per rung), and R-pvb
  condition     the fusion models with one MATTER condition removed (M4-mat / -I / -V6 / -Unknown / -cam and
                the same for M4-late), against M4 / M4-late; negative difference = the condition helped
  pattern_loo   R-full with the events of one pattern (V1..V6) removed, against R-full
  pattern_only  R-full scored from one pattern's events only (also: existence events only / quantity events only)
  flags         per pattern, how many P / HN / CN videos carry a trusted event of it, and the share that are P

Scores and events come from 07/10/10b unchanged; nothing is re-fitted, no rule is changed by this script.

  python scripts/34_rule_effects.py $S                   # val
  python scripts/34_rule_effects.py $S --split test      # only after the 12/14 freeze
Writes results/rule_effects_<split>.csv."""
from __future__ import annotations
import pickle
import numpy as np
import pandas as pd
from _common import parser, setup, videos, wd, EVAL_SUBSETS
from matter.engine.core import video_score
from matter.eval.metrics import auroc, unknown_as_zero, scene_bootstrap

PATTERNS = ["V1", "V2", "V3", "V4", "V5", "V6"]
LADDER = ["R-agn", "R-mat-obs", "R-mat", "R-full"]
CONDS = {"M4": ["M4-mat", "M4-I", "M4-V6", "M4-Unknown", "M4-cam"],
         "M4-late": ["M4-late-mat", "M4-late-I", "M4-late-V6", "M4-late-Unknown"]}
TASKS = {"E1 P vs CN": ("P", "CN"), "E2 P vs HN": ("P", "HN"), "E3 P vs HN+CN": ("P", "HN", "CN")}


def rescore(ids, events: dict, conf: dict, tau_c: float, keep) -> np.ndarray:
    """R-full video score from the events that pass keep(event); coverage (check_conf) is unchanged."""
    return np.array([video_score([e for e in events.get(v, []) if keep(e)], conf.get(v, []), tau_c)[0]
                     for v in ids], float)


def compare(view, task, y, scenes, scores: dict, ref: str, others: list, n_boot: int) -> list[dict]:
    S = {k: scores[k] for k in [ref] + others if k in scores}
    if ref not in S or len(S) < 2:
        return []
    res, diffs = scene_bootstrap(auroc, y, S, scenes, n_boot=n_boot)
    rows = [dict(view=view, task=task, model=ref, AUROC=res[ref]["est"], lo=res[ref]["lo"], hi=res[ref]["hi"])]
    for m in S:
        if m == ref:
            continue
        r = diffs[(ref, m)]                                          # ref - m; report m - ref
        d = dict(est=-r["est"], lo=-r["hi"], hi=-r["lo"])
        rows.append(dict(view=view, task=task, model=m, AUROC=res[m]["est"], lo=res[m]["lo"], hi=res[m]["hi"],
                         ref=ref, delta=d["est"], delta_lo=d["lo"], delta_hi=d["hi"],
                         reading="higher" if d["lo"] > 0 else ("lower" if d["hi"] < 0 else "not shown")))
    return rows


def flags(ids, sub, events: dict, tau_c: float) -> list[dict]:
    from matter.engine.core import trusted
    out = []
    base = {s: int((sub == s).sum()) for s in ("P", "HN", "CN")}
    for p in PATTERNS + ["existence (discrete)", "quantity (continuous)"]:
        hit = {s: 0 for s in base}
        for v, s in zip(ids, sub):
            ev = trusted(events.get(v, []), tau_c)
            if p.startswith("existence"):
                ok = any(e.source == "discrete" for e in ev)
            elif p.startswith("quantity"):
                ok = any(e.source != "discrete" for e in ev)
            else:
                ok = any(e.pattern == p for e in ev)
            hit[s] += ok
        n = sum(hit.values())
        out.append(dict(view="flags", task="-", model=p, n_flagged=n, P=hit["P"], HN=hit["HN"], CN=hit["CN"],
                        share_P=hit["P"] / n if n else np.nan, base_P=base["P"] / sum(base.values()),
                        recall_P=hit["P"] / base["P"] if base["P"] else np.nan))
    return out


def main():
    p = parser(__doc__)
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--fusion-tag", default="cf")
    p.add_argument("--rule", default="R-full")
    a, cfg = setup(p)
    R = wd(cfg, "results")
    if a.split == "test" and not any(R.glob("frozen_*")):
        raise SystemExit("test is read only after the freeze (prereg §16)")
    n_boot = int(cfg.get("eval", {}).get("bootstrap", 2000))
    FT = f"_{a.fusion_tag}" if a.fusion_tag else ""
    V = videos(cfg)
    V = V[V.subset.isin(EVAL_SUBSETS) & (V.split == a.split)]
    fus = pd.read_pickle(R / f"fusion_scores_e3{FT}.pkl")
    fus = fus[fus.split == a.split]
    m0 = fus[fus.model == "M0"].groupby("video_id").score.count()
    V = V[V.video_id.isin(m0.index)]                              # videos with learned scores (as in 26)
    ids, sub, scenes = V.video_id.to_numpy(), V.subset.to_numpy(), V.scene.to_numpy()

    scores = {}
    for m in ["M0", "M4", "M4-late"] + sum(CONDS.values(), []):
        g = fus[fus.model == m]
        if len(g):
            scores[m] = [gs.set_index("video_id").score.reindex(ids).to_numpy(float) for _, gs in g.groupby("seed")]
    rules = pd.read_pickle(R / "rule_scores.pkl")
    for m in LADDER + ["R-pvb"]:
        g = rules[rules.model == m].set_index("video_id")
        if len(g):
            scores[m] = unknown_as_zero(g.score.reindex(ids).to_numpy(float))
    st = pickle.load(open(R / "rule_events.pkl", "rb"))
    tc = st["chosen"][a.rule]["tau_c"]
    evs, cc = st["events"][a.rule], st["check_conf"][a.rule]
    full = rescore(ids, evs, cc, tc, lambda e: True)
    ref_rule = rules[rules.model == a.rule].set_index("video_id").score.reindex(ids).to_numpy(float)
    same = np.allclose(np.nan_to_num(full, nan=-9), np.nan_to_num(ref_rule, nan=-9))
    print(f"{a.rule} rescored from events matches rule_scores.pkl: {same}")
    if not same:
        raise SystemExit("rescoring does not reproduce the stored rule scores: stop")
    for pt in PATTERNS:
        scores[f"{a.rule} -{pt}"] = unknown_as_zero(rescore(ids, evs, cc, tc, lambda e, pt=pt: e.pattern != pt))
        scores[f"{a.rule} only {pt}"] = unknown_as_zero(rescore(ids, evs, cc, tc, lambda e, pt=pt: e.pattern == pt))
    scores[f"{a.rule} only existence"] = unknown_as_zero(rescore(ids, evs, cc, tc, lambda e: e.source == "discrete"))
    scores[f"{a.rule} only quantity"] = unknown_as_zero(rescore(ids, evs, cc, tc, lambda e: e.source != "discrete"))

    rows = []
    for task, keep in TASKS.items():
        sel = np.isin(sub, keep)
        y = (sub[sel] == "P").astype(int)
        S = {k: ([x[sel] for x in v] if isinstance(v, list) else v[sel]) for k, v in scores.items()}
        sc = scenes[sel]
        rows += compare("ladder", task, y, sc, S, "R-agn", ["R-mat-obs", "R-mat", "R-full", "R-pvb"], n_boot)
        rows += compare("condition", task, y, sc, S, "M4", ["M0"] + CONDS["M4"], n_boot)
        rows += compare("condition", task, y, sc, S, "M4-late", CONDS["M4-late"], n_boot)
        rows += compare("pattern_loo", task, y, sc, S, a.rule, [f"{a.rule} -{pt}" for pt in PATTERNS], n_boot)
        rows += compare("pattern_only", task, y, sc, S, a.rule,
                        [f"{a.rule} only {pt}" for pt in PATTERNS] + [f"{a.rule} only existence",
                                                                     f"{a.rule} only quantity"], n_boot)
    rows += flags(ids, sub, evs, tc)
    T = pd.DataFrame(rows)
    T.to_csv(R / f"rule_effects_{a.split}.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 400):
        for view in ["ladder", "condition", "pattern_loo", "pattern_only"]:
            t = T[(T.view == view) & (T.task == "E3 P vs HN+CN")]
            print(f"\n== {view} (E3; E1/E2 in the CSV)")
            print(t[["model", "AUROC", "delta", "delta_lo", "delta_hi", "reading"]].round(3).to_string(index=False))
        print("\n== flags (trusted events per pattern)")
        print(T[T.view == "flags"][["model", "n_flagged", "P", "HN", "CN", "share_P", "base_P", "recall_P"]]
              .round(3).to_string(index=False))
    print("->", R / f"rule_effects_{a.split}.csv")


if __name__ == "__main__":
    main()
