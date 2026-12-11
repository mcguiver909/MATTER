"""Pilot step 4: human verification sheet of candidate events (independent of the heuristic cause labels).

  python scripts/63_pilot_sheet.py $S [--split dev] [--n 100] [--seed 0] [--prefer-val]

Sampling (stratified, model-score-free): violation-labelled candidates (P, expert-matched), 'unknown' (near an expert
time), and normals from CN *and* P/HN, spread over heuristic causes (occlusion_return, occlusion_noreturn, exit,
carried, tracker_miss, container, other) and kinds (D/A/R). Where possible a normal candidate is drawn from the same
scene as a sampled violation (matched pairs). Writes <work>/pilot/sheet_<split>.csv with columns:
  sheet_id, video_id, video_path, scene, generator, subset, kind, prompt, obj_id, t, t_c, t_v, window_start, window_end,
  stratum, annotator, human_cause, human_time, human_object_ok, human_confidence, notes
human_cause vocabulary: real_vanish, real_appear, occlusion_return, exit_frame, carried_by_hand, into_container,
  segmentation_failure, id_switch, occlusion_no_return, unobservable, other. The model scores are NOT in the sheet.
"""
from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd

from _common import parser, setup, videos  # noqa: E402
from matter.config import work_dir  # noqa: E402

CAUSES = ["occlusion_return", "occlusion_noreturn", "exit", "carried", "tracker_miss", "container", "other"]


def main():
    p = parser("pilot sheet")
    p.add_argument("--split", default="dev")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--prefer-val", action="store_true")
    a, cfg = setup(p)
    rng = np.random.default_rng(a.seed)
    df = pd.read_pickle(work_dir(cfg, "pilot") / f"candidates_{a.split}.pkl")
    assert not (df.split == "test").any()
    V = videos(cfg).set_index("video_id")
    if a.prefer_val and (df.split == "val").any():
        df = df[df.split == "val"]
    picks = []
    # 1. violations (up to 30% of n), 2. unknown (10%), 3. normals from CN (35%) and P/HN (25%) spread over causes/kinds
    quota = dict(violation=int(0.3 * a.n), unknown=int(0.1 * a.n), normal_cn=int(0.35 * a.n))
    quota["normal_p"] = a.n - sum(quota.values())
    viol = df[df.label == "violation"]
    v_pick = viol.sample(min(quota["violation"], len(viol)), random_state=a.seed) if len(viol) else viol
    picks.append(v_pick.assign(stratum="violation"))
    unk = df[df.label == "unknown"]
    picks.append(unk.sample(min(quota["unknown"], len(unk)), random_state=a.seed).assign(stratum="unknown") if len(unk) else unk)
    for key, mask in (("normal_cn", (df.label == "normal") & (df.subset == "CN")),
                      ("normal_p", (df.label == "normal") & (df.subset != "CN"))):
        pool = df[mask]
        if not len(pool):
            continue
        # matched: prefer scenes of sampled violations first
        same_scene = pool[pool.scene.isin(set(v_pick.scene))] if len(v_pick) else pool.iloc[0:0]
        per = max(1, quota[key] // (len(CAUSES) * 2))
        chosen = []
        for cause in CAUSES:
            for kind in ("D", "A", "R"):
                sub = pool[(pool.cause == cause) & (pool.kind == kind)]
                sub_m = same_scene[(same_scene.cause == cause) & (same_scene.kind == kind)]
                take = pd.concat([sub_m.sample(min(len(sub_m), per), random_state=a.seed),
                                  sub.sample(min(len(sub), per), random_state=a.seed)]).drop_duplicates(["video_id", "track", "t"])
                chosen.append(take.head(per))
        ch = pd.concat(chosen) if chosen else pool.iloc[0:0]
        if len(ch) < quota[key]:
            rest = pool.drop(ch.index, errors="ignore")
            ch = pd.concat([ch, rest.sample(min(quota[key] - len(ch), len(rest)), random_state=a.seed)])
        picks.append(ch.head(quota[key]).assign(stratum=f"{key}:{cause}" if False else key))
    sheet = pd.concat(picks).sample(frac=1, random_state=a.seed).reset_index(drop=True)
    out = pd.DataFrame(dict(
        sheet_id=np.arange(1, len(sheet) + 1), video_id=sheet.video_id,
        video_path=sheet.video_id.map(lambda v: V.loc[v, "video_path"] if v in V.index and "video_path" in V else ""),
        scene=sheet.scene, generator=sheet.model, subset=sheet.subset, kind=sheet.kind, prompt=sheet.prompt,
        obj_id=sheet.obj_id, t=sheet.t.round(2), t_c=sheet.t_c.round(2), t_v=sheet.t_v.round(2),
        window_start=(sheet.t - 1.0).clip(lower=0).round(2), window_end=(sheet.t_c + 1.0).round(2),
        stratum=sheet.stratum, heuristic_cause_hidden=sheet.cause,   # keep for analysis; hide this column when annotating
        annotator="", human_cause="", human_time="", human_object_ok="", human_confidence="", notes=""))
    f = work_dir(cfg, "pilot") / f"sheet_{a.split}.csv"
    out.to_csv(f, index=False)
    print(out.stratum.value_counts().to_string()); print("wrote", f, "(drop column heuristic_cause_hidden before annotating)")


if __name__ == "__main__":
    main()
