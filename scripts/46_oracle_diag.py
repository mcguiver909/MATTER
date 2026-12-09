"""Diagnostic (val only, 12/09 after 44 val): is the RAVE time failure in the candidates or in the choice among them?

For each val RAVE video with an expert time, three candidate pools of the final rule's run (default work_v1b):
  L0 raw     : every vanish / appear candidate of a non-tool track (a track simply ends / starts)
  L1 verified: L0 candidates that passed the existence checks (occlusion, edge, re-segmentation, v1b checks)
  L2 trusted : the trusted V1 / V2 events the rule picks its top event from
and per pool:
  has_cand  : videos with at least one candidate
  oracle    : a candidate lies within tol of an expert time (the best any choice rule could do)
  random    : expected hit of picking one candidate at random (what a choice rule must beat)
  n_cand    : median candidates per video
plus the current pick (top trusted event) and how many picks sit in the last 0.5 s of the video.
Reads nothing from test.

  python scripts/46_oracle_diag.py $S
"""
from __future__ import annotations
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from _common import parser, setup, videos, load_all_series, EVAL_SUBSETS
from matter.eval import rave as RV
from matter.engine.core import trusted


def near(t, g, tol):
    return any(max(a - t, 0.0, t - b) <= tol for a, b, *_ in g)


def main():
    p = parser(__doc__)
    p.add_argument("--work", default="work")
    p.add_argument("--rwork", default="work_v1b")
    p.add_argument("--rule", default="R-exist")
    a, cfg = setup(p)
    work, rwork = Path(a.work), Path(a.rwork)
    V = videos(cfg)
    V = V[V.subset.isin(EVAL_SUBSETS) & (V.split == "val")].reset_index(drop=True)
    ids = V.video_id[RV.rave_mask(V)].tolist()
    S = pd.read_pickle(work / "statements_llm.pkl")
    gts = RV.gt_from_statements(S, ids)
    ev = pickle.load(open(rwork / "results" / "rule_events.pkl", "rb"))
    tau = ev["chosen"][a.rule]["tau_c"]
    events = ev["events"][a.rule]
    cfg["paths"]["work"] = str(rwork)
    tv = [v for v in ids if v in gts]
    series = load_all_series(cfg, tv)
    tv = [v for v in tv if v in series]
    dur = dict(zip(V.video_id, V.duration)) if "duration" in V else {}

    rows = []
    for v in tv:
        g = gts[v]
        objs = [o for o in series[v]["objs"] if o.obj.split("#")[0] not in RV.TOOLS]
        L0 = [d.t for o in objs for d in o.disc if d.kind in ("vanish", "appear") and np.isfinite(d.t)]
        L1 = [d.t for o in objs for d in o.disc if d.kind in ("vanish", "appear") and d.verified and np.isfinite(d.t)]
        L2 = [e.t for e in trusted(events.get(v, []), tau)
              if e.source == "discrete" and e.pattern in RV.EXIST and np.isfinite(e.t)]
        top = RV.top_event(events.get(v, []), tau)
        T_end = dur.get(v, np.nan)
        if not np.isfinite(T_end):
            ts = [o.t[-1] for o in series[v]["objs"] if len(o.t)]
            T_end = max(ts) if ts else np.nan
        r = dict(video_id=v, top_t=top.t if top else np.nan, top_obj=top.obj if top else "", end=T_end)
        for name, L in (("L0 raw", L0), ("L1 verified", L1), ("L2 trusted", L2)):
            for tol in (0.5, 1.0):
                h = [near(t, g, tol) for t in L]
                r[f"{name}|oracle@{tol}"] = float(any(h))
                r[f"{name}|random@{tol}"] = float(np.mean(h)) if h else 0.0
            r[f"{name}|n"] = len(L)
        for tol in (0.5, 1.0):
            r[f"top|hit@{tol}"] = float(top is not None and near(top.t, g, tol))
        rows.append(r)
    D = pd.DataFrame(rows)
    out = []
    for name in ("L0 raw", "L1 verified", "L2 trusted"):
        n = D[f"{name}|n"]
        out.append(dict(pool=name, videos=len(D), has_cand=int((n > 0).sum()), median_n=float(n[n > 0].median()) if (n > 0).any() else 0,
                        **{f"oracle@{t}": D[f"{name}|oracle@{t}"].mean() for t in (0.5, 1.0)},
                        **{f"random@{t}": D[f"{name}|random@{t}"].mean() for t in (0.5, 1.0)}))
    out.append(dict(pool="current pick (top trusted)", videos=len(D), has_cand=int(D.top_t.notna().sum()),
                    **{f"oracle@{t}": D[f"top|hit@{t}"].mean() for t in (0.5, 1.0)}))
    O = pd.DataFrame(out)
    pd.set_option("display.width", 200)
    print(f"val RAVE videos with an expert time and series: {len(D)}  (rule {a.rule}, tau_C {tau}, run {rwork})")
    print("rates are over all these videos (a video without a candidate counts as a miss)")
    print(O.round(3).to_string(index=False))
    late = D.top_t.notna() & (D.end - D.top_t <= 0.5)
    print(f"current picks in the last 0.5 s of the video: {int(late.sum())} of {int(D.top_t.notna().sum())}")
    f = work / "results" / "oracle_diag_val.csv"
    D.to_csv(f, index=False)
    print(f"per video -> {f}")


if __name__ == "__main__":
    main()
