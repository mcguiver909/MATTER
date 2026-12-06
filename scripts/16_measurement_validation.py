"""Measurement validation (plan §5.5): sample the shared validation set and score human marks.

  sample : ~100 videos from train/val (development) or, after the freeze, from test (final; --final)
           strata: container liquid (level), occlusion / leaving-the-frame (existence), others for tracking,
           material and interaction checks. The first --scratch videos per stratum are marked from scratch by
           a person (no pipeline draft shown); the rest are corrected drafts. Writes measurement_tasks.csv for
           tools/annotate.html and the keep list for raw outputs (04_extract.py --keep-raw).
  score  : compares tools/annotate.html marks (measurement_marks.csv) with the pipeline:
           level h/H error and increase / same / decrease direction agreement (tolerance --dir-tol),
           occlusion intervals: trusted V1 / V2 / V5 inside 'occluded' or 'offscreen' intervals = false alarms,
           and the share handled as Unknown; reported separately for from-scratch and corrected items and with
           the number of videos / objects / frames actually used per metric.
  rigid size on real footage (Physics-IQ) is run by 20_real_videos.py.
"""
import re
import numpy as np
import pandas as pd
from _common import parser, setup, videos, wd, load_all_series
from matter.perception.prompts import NOUN2MAT, CONTAINERS
from matter.engine.core import trusted, resolve

p = parser(__doc__)
p.add_argument("mode", choices=["sample", "score"])
p.add_argument("--n", type=int, default=100)
p.add_argument("--scratch", type=int, default=10, help="from-scratch items per stratum (level, occlusion)")
p.add_argument("--final", action="store_true", help="sample from the test split (only after the freeze)")
p.add_argument("--marks", default=None)
p.add_argument("--dir-tol", type=float, default=0.02)
a, cfg = setup(p)
V = videos(cfg)
out_dir = wd(cfg, "results")
tag = "final" if a.final else "dev"

if a.mode == "sample":
    pool = V[V.split.isin(["test"] if a.final else ["train", "val"]) & V.subset.isin(["P", "P_unk", "HN", "CN"])].copy()
    cap = pool.caption.fillna("").str.lower()
    liquid = cap.map(lambda c: any(n in c for n, m in NOUN2MAT.items() if m == "liquid") and any(k in c for k in CONTAINERS))
    occl = cap.str.contains(r"\bhand|hold|pick|put|place|move|carry", regex=True) & ~liquid
    rng = np.random.default_rng(1 if a.final else 0)
    k = a.n // 3
    take = []
    for name, m in (("level", liquid), ("occlusion", occl), ("general", ~(liquid | occl))):
        d = pool[m]
        d = d.sample(min(k if name != "general" else a.n - 2 * k, len(d)), random_state=int(rng.integers(1e6)))
        take.append(d.assign(stratum=name))
    S = pd.concat(take)
    S["from_scratch"] = S.groupby("stratum").cumcount() < a.scratch
    S.loc[S.stratum == "general", "from_scratch"] = False
    rows = []
    for _, r in S.iterrows():
        typ = {"level": "level", "occlusion": "occlusion", "general": "occlusion"}[r.stratum]
        times = ";".join(f"{x:.2f}" for x in np.linspace(0.5, 4.5, 5)) if typ == "level" else ""
        obj = next((n for n in sorted(NOUN2MAT, key=len, reverse=True) if re.search(rf"\b{n}", (r.caption or "").lower())), "")
        rows.append(dict(task_id=f"{tag}{len(rows):03d}", filename=r.filename, video_id=r.video_id, type=typ,
                         times=times, object=obj, stratum=r.stratum, from_scratch=bool(r.from_scratch), split=r.split))
    T = pd.DataFrame(rows)
    T.to_csv(out_dir / f"measurement_tasks_{tag}.csv", index=False, encoding="utf-8-sig")
    T.filename.to_csv(out_dir / f"keep_raw_{tag}.txt", index=False, header=False)
    print(T.groupby(["stratum", "from_scratch"]).size(), f"\n-> measurement_tasks_{tag}.csv, keep_raw_{tag}.txt")
else:
    T = pd.read_csv(out_dir / f"measurement_tasks_{tag}.csv")
    M = pd.read_csv(a.marks)
    M = M.merge(T[["task_id", "video_id", "from_scratch"]], on="task_id", how="left")
    data = load_all_series(cfg, M.video_id.unique())
    import pickle
    R = wd(cfg, "results")
    ev = pickle.load(open(R / "rule_events.pkl", "rb")) if (R / "rule_events.pkl").exists() else None
    res = {}
    # level
    L = M[M.type == "level"].copy()
    L["hH"] = L["values"].str.extract(r"hH=([0-9.]+)").astype(float)
    recs = []
    for _, r in L.dropna(subset=["hH"]).iterrows():
        d = data.get(r.video_id)
        if d is None:
            continue
        liq = [o for o in d["objs"] if o.material == "liquid"]
        if not liq:
            recs.append(dict(task_id=r.task_id, t=r.t, human=r.hH, auto=np.nan, scratch=r.from_scratch))
            continue
        o = liq[0]
        i = int(np.argmin(abs(o.t - float(r.t))))
        recs.append(dict(task_id=r.task_id, t=float(r.t), human=r.hH, auto=float(o.q[i]), scratch=r.from_scratch))
    Lr = pd.DataFrame(recs)
    for sc, g in Lr.groupby("scratch") if len(Lr) else []:
        ok = g.dropna()
        dirs = []
        for _, gg in ok.sort_values("t").groupby("task_id"):
            hd = np.sign(np.where(np.abs(np.diff(gg.human)) > a.dir_tol, np.diff(gg.human), 0))
            ad = np.sign(np.where(np.abs(np.diff(gg.auto)) > a.dir_tol, np.diff(gg.auto), 0))
            dirs += list(hd == ad)
        res[f"level_{'scratch' if sc else 'corrected'}"] = dict(
            videos=int(g.task_id.nunique()), frames=int(len(g)), measured_frames=int(len(ok)),
            abs_error_median=float(np.median(np.abs(ok.human - ok.auto))) if len(ok) else None,
            abs_error_p95=float(np.quantile(np.abs(ok.human - ok.auto), .95)) if len(ok) else None,
            direction_agreement=float(np.mean(dirs)) if dirs else None, direction_pairs=len(dirs))
    # occlusion / leaving the frame
    O = M[M.type == "occlusion"].copy()
    O["end"] = O["values"].str.extract(r"end=([0-9.]+)").astype(float)
    O["kind"] = O["values"].str.extract(r"kind=(\w+)")
    O["object"] = O["values"].str.extract(r"object=([^;]*)")
    if ev is not None and len(O):
        tau_c = ev["chosen"]["R-full"]["tau_c"]
        rows = []
        for _, r in O[O.kind.isin(["occluded", "offscreen"])].iterrows():
            inwin = lambda e: (e.pattern in ("V1", "V2", "V5") and float(r.t) - 0.5 <= e.t <= r.end + 1.0
                               and (not r.object or e.obj.startswith(str(r.object))))
            all_ev = ev["events"]["R-full"].get(r.video_id, [])
            tr_w, un_w = resolve(all_ev, tau_c)
            tr_w, un_w = [e for e in tr_w if inwin(e)], [e for e in un_w if inwin(e)]
            rows.append(dict(scratch=r.from_scratch, false_alarm=bool(tr_w), unknown=bool(un_w) and not tr_w,
                             none=not (tr_w or un_w)))
        Or = pd.DataFrame(rows)
        for sc, g in Or.groupby("scratch") if len(Or) else []:
            res[f"occlusion_{'scratch' if sc else 'corrected'}"] = dict(intervals=int(len(g)),
                                                                        false_alarm_rate=float(g.false_alarm.mean()),
                                                                        unknown_rate=float(g.unknown.mean()),
                                                                        no_event_rate=float(g.none.mean()))
        vanished = O[O.kind == "vanished"]
        hits = [any(e.pattern == "V1" and abs(e.t - float(r.t)) <= 0.5
                    for e in trusted(ev["events"]["R-full"].get(r.video_id, []), tau_c)) for _, r in vanished.iterrows()]
        res["true_vanish_recall"] = dict(n=len(hits), recall=float(np.mean(hits)) if hits else None)
    import json
    json.dump(res, open(out_dir / f"measurement_validation_{tag}.json", "w"), indent=2, default=float)
    print(json.dumps(res, indent=2, default=float))
