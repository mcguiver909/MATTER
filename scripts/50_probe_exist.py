"""Quick probe (12/11): did a measurement change move the existence-candidate outcomes?  CPU, val only, minutes.

Compares two series folders video by video on the val split (default: work_v1b/series vs work_v2geo/series):
  outcome shares  : verified / held by reason, per subset (P, HN, CN)
  coverage        : videos with >= 1 verified existence candidate, per subset
  raw separation  : AUROC (E3, val) of simple counts: #verified vanish+appear, #verified non-transient
  geo outcomes    : for the new folder, the 'geo:' tag distribution (revealed / flat / occluded_depth / ...)
No thresholds, no learning: this is the earliest signal that a change does anything, before the full chain.

  python scripts/50_probe_exist.py $S --a work_v1b --b work_v2geo
  python scripts/50_probe_exist.py $S --a work_v1b --b work_v2geo --ids work_v2geo/probe_ids.csv   (subset only)
"""
from __future__ import annotations
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from _common import parser, setup, videos, EVAL_SUBSETS


def load_folder(cfg, folder: Path, ids):
    from matter.pipeline import load
    from matter.engine.series import apply_min_area
    thr = cfg["measure"].get("min_object_area", 0.001)
    out = {}
    for v in ids:
        f = folder / "series" / f"{v}.pkl"
        if f.exists():
            d = load(f)
            d["objs"] = apply_min_area(d["objs"], thr)
            out[v] = d
    return out


def summarise(name, data, V):
    rows, geo = [], Counter()
    for r in V.itertuples():
        d = data.get(r.video_id)
        if d is None:
            continue
        ex = [x for o in d["objs"] for x in o.disc if x.kind in ("vanish", "appear")]
        rows.append(dict(video_id=r.video_id, subset=r.subset, y=int(r.subset == "P"), n_cand=len(ex),
                         n_verified=sum(x.verified for x in ex),
                         n_verified_nt=sum(x.verified and not x.transient for x in ex),
                         c_meas_verified=float(np.mean([x.c_meas for x in ex if x.verified])) if any(x.verified for x in ex) else np.nan))
        for k, n in (d["stats"].get("exist_reasons") or {}).items():
            geo[(r.subset, k)] += n
    D = pd.DataFrame(rows)
    return D, geo


def main():
    p = parser(__doc__)
    p.add_argument("--a", default="work_v1b")
    p.add_argument("--b", default="work_v2geo")
    p.add_argument("--ids", default=None, help="CSV with video_id: restrict to these (both folders)")
    p.add_argument("--split", default="val")
    a, cfg = setup(p)
    from sklearn.metrics import roc_auc_score
    V = videos(cfg)
    V = V[V.subset.isin(EVAL_SUBSETS) & (V.split == a.split)]
    assert a.split != "test"
    if a.ids:
        V = V[V.video_id.isin(set(pd.read_csv(a.ids).video_id.astype(str)))]
    res = {}
    for tag, folder in (("A " + a.a, Path(a.a)), ("B " + a.b, Path(a.b))):
        D, geo = summarise(tag, load_folder(cfg, folder, V.video_id), V)
        res[tag] = (D, geo)
    common = set.intersection(*[set(D.video_id) for D, _ in res.values()])
    print(f"{a.split}: {len(V)} videos; measured in both: {len(common)}")
    for tag, (D, geo) in res.items():
        D = D[D.video_id.isin(common)]
        print(f"\n== {tag}")
        g = D.groupby("subset").agg(videos=("y", "size"), cand_per_video=("n_cand", "mean"),
                                    verified_per_video=("n_verified", "mean"),
                                    share_with_verified=("n_verified", lambda x: (x > 0).mean()),
                                    share_with_verified_nt=("n_verified_nt", lambda x: (x > 0).mean()),
                                    mean_C=("c_meas_verified", "mean"))
        print(g.round(3).to_string())
        if D.y.nunique() == 2:
            print(f"  AUROC E3 of #verified: {roc_auc_score(D.y, D.n_verified):.3f};  of #verified non-transient: "
                  f"{roc_auc_score(D.y, D.n_verified_nt):.3f};  of #candidates: {roc_auc_score(D.y, D.n_cand):.3f}")
        if not geo:
            print("  (no exist_reasons recorded in these series)")
            continue
        G = pd.Series(geo).rename("n").reset_index().rename(columns={"level_0": "subset", "level_1": "reason"})
        G["base"] = G.reason.str.split("|").str[0]
        G["geo"] = G.reason.str.extract(r"geo:(\w+)")[0].fillna("")
        tot = G.groupby("subset").n.transform("sum")
        G["share"] = G.n / tot
        top = G.sort_values(["subset", "n"], ascending=[True, False]).groupby("subset").head(8)
        print("  outcomes (top per subset):")
        print(top[["subset", "base", "geo", "n", "share"]].round(3).to_string(index=False))
        if (G.geo != "").any():
            print("  geo check outcomes on verified candidates:")
            print(G[G.geo != ""].groupby(["subset", "geo"]).n.sum().unstack(fill_value=0).to_string())
    A, B = [res[k][0].set_index("video_id").loc[sorted(common)] for k in res]
    d = (B.n_verified - A.n_verified)
    print(f"\nper-video change in #verified (B - A): mean {d.mean():+.2f}; videos gained {int((d > 0).sum())}, "
          f"lost {int((d < 0).sum())}, same {int((d == 0).sum())}")
    print("  by subset:", d.groupby(A.subset).mean().round(2).to_dict())


if __name__ == "__main__":
    main()
