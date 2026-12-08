"""Fine-grained evaluation on the 200 human-checked statements (prereg §15, registered 12/08 before any result).

Joins the second checker's answers (Y/N/U, pattern) to their videos through the server-only key, then compares
them with the rule detector R-full (settings fixed by 07; no learned model): the video verdict of the cascade,
the patterns and the times of its trusted events. The statement text is used for grading only (its first
timestamp); the detector never sees it. Nothing here changes a rule or a setting.

  python scripts/33_human_subset.py $S --human work/results/label_check_200_jayeon.csv            # train + val
  python scripts/33_human_subset.py $S --human ... --split test     # only after the 12/14 freeze (prereg §15)

Writes results/human200_<split>.csv (one row per statement) and results/human200_summary_<split>.csv.
The key and the human CSV contain expert sentences: keep them and these outputs out of git."""
from __future__ import annotations
import importlib.util
import pickle
import re
import numpy as np
import pandas as pd
from _common import parser, setup, videos, load_all_series, wd, ROOT, EVAL_SUBSETS
from matter.engine.core import trusted, EXEMPT

TS = re.compile(r"(\d+(?:\.\d+)?)\s*(?:s\b|sec|seconds?)")      # same rule as 17_build_gt_events
VERDICTS = ["violation", "consistent", "no_theta", "unobserved", "untracked"]
TOL = (0.5, 1.0)                                                   # main, secondary (seconds)
LIQ = ("liquid", "liquid_surface")


def first_time(statement: str) -> float:
    ts = [float(x) for x in TS.findall(str(statement)) if float(x) < 30]
    return ts[0] if ts else np.nan


def join(H: pd.DataFrame, K: pd.DataFrame) -> pd.DataFrame:
    """Human answers + key, by the sheet number (no = id) and checked by the statement text."""
    H = H.rename(columns=lambda c: "human" if c.startswith("사람_보존위반") else ("human_pattern" if c.startswith("사람_패턴") else c))
    H = H.assign(statement=H.statement.astype(str).str.strip())
    K = K.assign(statement=K.statement.astype(str).str.strip())
    J = H.merge(K[["id", "statement", "video_id"]], left_on="no", right_on="id", how="left", suffixes=("", "_key"))
    bad = J.video_id.isna() | (J.statement != J.statement_key)
    if bad.any():                                                  # fall back to the text for rows whose number moved
        by_text = K.drop_duplicates("statement").set_index("statement").video_id
        J.loc[bad, "video_id"] = J.loc[bad, "statement"].map(by_text)
    if J.video_id.isna().any():
        raise SystemExit(f"{int(J.video_id.isna().sum())} statements not found in the key: wrong key file?")
    return J.drop(columns=[c for c in ("id", "statement_key") if c in J])


def material_class(objs: list) -> str:
    mats = {o.material for o in objs if o.material not in EXEMPT and np.isfinite(o.q).sum() >= 2}
    return "liquid" if mats & set(LIQ) else ("rigid" if "rigid" in mats else "not measured")


def statement_rows(J: pd.DataFrame, verdict: dict, events: dict, material: dict) -> pd.DataFrame:
    rows = []
    for r in J.itertuples():
        ev = events.get(r.video_id, [])
        t0 = first_time(r.statement)
        pat = r.human_pattern if isinstance(r.human_pattern, str) and r.human_pattern else None
        row = dict(no=r.no, video_id=r.video_id, subset=getattr(r, "subset", "P"),
                   processed=bool(getattr(r, "processed", True)), human=r.human, human_pattern=pat, t_statement=t0,
                   verdict=verdict.get(r.video_id, "untracked"), material=material.get(r.video_id, "not measured"),
                   matter_patterns="|".join(sorted({e.pattern for e in ev})), n_events=len(ev),
                   pattern_hit=(pat in {e.pattern for e in ev}) if pat else np.nan)
        for tol in TOL:
            ok = np.isfinite(t0)
            row[f"time_any_{tol}"] = any(abs(e.t - t0) <= tol for e in ev) if ok else np.nan
            row[f"time_pat_{tol}"] = any(abs(e.t - t0) <= tol and e.pattern == pat for e in ev) if ok and pat else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def boot_diff(yv: np.ndarray, viol: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple:
    """Violation rate on human-Y videos minus human-N videos, with a video-bootstrap 95% CI."""
    rng = np.random.default_rng(seed)
    d = viol[yv].mean() - viol[~yv].mean() if yv.any() and (~yv).any() else np.nan
    bs = []
    iy, inn = np.flatnonzero(yv), np.flatnonzero(~yv)
    for _ in range(n_boot if np.isfinite(d) else 0):
        bs.append(viol[rng.choice(iy, len(iy))].mean() - viol[rng.choice(inn, len(inn))].mean())
    lo, hi = (np.percentile(bs, [2.5, 97.5]) if bs else (np.nan, np.nan))
    return float(d), float(lo), float(hi)


def summary(R: pd.DataFrame, n_boot: int = 2000) -> pd.DataFrame:
    """Videos outside the processed subsets (HN beyond the 600 sampled, out-of-scope P, ...) were never run through
    perception: they are counted, not graded (12/08 addendum to §15). 'tracked' (supplementary, added after the
    first run) also drops perception failures, to separate them from what the rules decide."""
    out = []
    R = R[R.human.isin(["Y", "N"])]
    for grp, g in R[~R.processed].groupby("subset"):
        out.append(dict(material="not processed", metric=f"0 not processed: {grp}", n=int(g.video_id.nunique()),
                        n_statements=len(g), n_videos_Y=int(g[g.human == "Y"].video_id.nunique())))
    R = R[R.processed]
    views = [("all", R), ("tracked (suppl.)", R[R.verdict != "untracked"])]
    views += [(m, R[R.material == m]) for m in ("rigid", "liquid", "not measured")]
    for mat, S in views:
        if S.empty:
            continue
        Vd = S.groupby("video_id").agg(human_y=("human", lambda h: (h == "Y").any()), verdict=("verdict", "first"))
        yv, viol = Vd.human_y.to_numpy(bool), (Vd.verdict == "violation").to_numpy(float)
        d, lo, hi = boot_diff(yv, viol, n_boot)
        base = dict(material=mat, n_statements=len(S), n_videos=len(Vd), n_videos_Y=int(yv.sum()),
                    n_videos_N=int((~yv).sum()))
        out.append(base | dict(metric="1 violation rate Y-N (videos)", value=d, ci_lo=lo, ci_hi=hi))
        for grp, g in (("Y", Vd[yv]), ("N", Vd[~yv])):
            for v in VERDICTS:
                out.append(base | dict(metric=f"1 verdict share {grp}: {v}", value=float((g.verdict == v).mean())
                                       if len(g) else np.nan, n=int((g.verdict == v).sum())))
        Y = S[S.human == "Y"]
        for p in ("V1", "V2", "V3", "V4", "V5", "V6"):
            h = Y[Y.human_pattern == p].pattern_hit
            if len(h):
                out.append(base | dict(metric=f"2 pattern hit {p}", value=float(h.mean()) if p in ("V1", "V2") else np.nan,
                                       n=int(h.sum()), of=len(h)))
        for tol in TOL:
            for kind in ("any", "pat"):
                h = Y[f"time_{kind}_{tol}"].dropna()
                out.append(base | dict(metric=f"3 time match ±{tol}s ({'same pattern' if kind == 'pat' else 'any pattern'})",
                                       value=float(h.astype(float).mean()) if len(h) else np.nan,
                                       n=int(h.astype(bool).sum()), of=len(h)))
    return pd.DataFrame(out)


def main():
    p = parser(__doc__)
    p.add_argument("--human", required=True, help="the checker's CSV (no, 사람_보존위반, 사람_패턴, statement)")
    p.add_argument("--key", default=None, help="default results/label_check_200_key.csv (server only)")
    p.add_argument("--split", default="trainval", choices=["trainval", "test"])
    p.add_argument("--rule", default="R-full")
    a, cfg = setup(p)
    R_ = wd(cfg, "results")
    if a.split == "test" and not any(R_.glob("frozen_*")):
        raise SystemExit("test videos are graded only after the freeze (prereg §15): run 26 --freeze first")
    H = pd.read_csv(a.human, encoding="utf-8-sig")
    K = pd.read_csv(a.key or R_ / "label_check_200_key.csv")
    J = join(H, K)
    V = videos(cfg).set_index("video_id")
    J["split"] = J.video_id.map(V["split"])
    J["subset"] = J.video_id.map(V["subset"])
    keep = J.split.isin(["train", "val"]) if a.split == "trainval" else (J.split == "test")
    print(f"statements: {len(J)} | in this split: {int(keep.sum())} | not in the extracted set: {int(J.split.isna().sum())}")
    J = J[keep]

    spec = importlib.util.spec_from_file_location("ra", ROOT / "scripts" / "26_registered_analyses.py")
    ra = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ra)
    settings = pickle.load(open(R_ / "rule_events.pkl", "rb"))
    tc = settings["chosen"][a.rule]["tau_c"]
    evs, cc = settings["events"].get(a.rule, {}), settings["check_conf"].get(a.rule, {})
    th = pickle.load(open(wd(cfg, "calib") / "thresholds_mat.pkl", "rb"))
    ids = sorted(set(J.video_id))
    data = load_all_series(cfg, ids)
    J["processed"] = J.subset.isin(EVAL_SUBSETS)                  # perception was run on these subsets only
    print("not processed (never extracted):", J[~J.processed].groupby("subset").video_id.nunique().to_dict())
    verdict = {v: ra.cascade(data[v]["objs"], th, tc, evs.get(v, []), cc.get(v, [])) if v in data else "untracked"
               for v in ids}
    material = {v: material_class(data[v]["objs"]) if v in data else "not measured" for v in ids}
    events = {v: trusted(evs.get(v, []), tc) for v in ids}
    R = statement_rows(J, verdict, events, material)
    R.to_csv(R_ / f"human200_{a.split}.csv", index=False)
    T = summary(R, cfg.get("eval", {}).get("bootstrap", 2000))
    T.to_csv(R_ / f"human200_summary_{a.split}.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        show = T[T.material.isin(["all", "not processed"])]
        print(show[["material", "metric", "value", "ci_lo", "ci_hi", "n", "of", "n_videos_Y", "n_videos_N"]]
              .round(3).to_string(index=False))
    print("->", R_ / f"human200_summary_{a.split}.csv")


if __name__ == "__main__":
    main()
