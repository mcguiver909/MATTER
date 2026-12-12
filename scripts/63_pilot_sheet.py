"""Pilot step 4: human verification sheet of candidate events (independent of the heuristic cause labels).

  python scripts/63_pilot_sheet.py $S [--split dev] [--n 100] [--seed 0] [--prefer-val]

Sampling (stratified, model-score-free): violation-labelled candidates (P, expert-matched), 'unknown' (near an expert
time), and normals from CN *and* P/HN, spread over heuristic causes (occlusion_return, occlusion_noreturn, exit,
carried, tracker_miss, container, other) and kinds (D/A/R). Where possible a normal candidate is drawn from the same
scene as a sampled violation (matched pairs).

Blind by construction (audit I-17). Three files in <work>/pilot/:
  sheet_<split>.csv      annotator A: sheet_id, video_id, cand_id, kind, t, figure + empty answer columns
  sheet_<split>_B.csv    annotator B: the same columns for a random 20% of the rows (Cohen's kappa in 66)
  sheet_<split>_key.csv  cand_id -> track, stratum, subset, generator, label, heuristic cause. NOT for annotators.
and <work>/pilot/sheet_<split>/<cand_id>.png: frames around the event with the target object outlined.
No subset, generator, stratum, label, heuristic cause or model score appears in the annotator files or figures.
Existing sheets are never overwritten (they may hold answers).
human_cause vocabulary: real_vanish, real_appear, occlusion_return, exit_frame, carried_by_hand, into_container,
  segmentation_failure, id_switch, occlusion_no_return, unobservable, other.
"""
from __future__ import annotations
import hashlib
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from _common import parser, setup, videos, load_raw, pmap  # noqa: E402
from matter.config import work_dir  # noqa: E402
from matter.pilot_viz import overlay  # noqa: E402

CAUSES = ["occlusion_return", "occlusion_noreturn", "exit", "carried", "tracker_miss", "container", "other"]


def figure(job, cfg, raw, out_dir):
    """Two rows: the whole frame with the target outlined, and the same frames without any drawing."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matter.video import read_frames
    P = load_raw(cfg, raw, job["video_id"])
    frames, _, _, _ = read_frames(job["video_path"])
    fps, n = float(P["fps"]), min(int(P["n_native"]), len(frames))
    tr = P["tracks"][job["track"]]
    t = int(round(job["t"] * fps))
    seen = np.array(sorted(tr["masks"]))
    ref = seen[seen >= t][0] if job["kind"] == "A" and (seen >= t).any() else seen[seen < t][-1] if (seen < t).any() else seen[0]
    ds = [-1, -0.5, -2 / fps, 0, 0.5, 1]
    fig, ax = plt.subplots(2, len(ds), figsize=(22, 8))
    for i, d in enumerate(ds):
        f = int(np.clip(t + round(d * fps), 0, n - 1))
        img = overlay(frames[f], [tr["masks"].get(f)], [(230, 60, 50)], alpha=0.25)
        if tr["masks"].get(f) is None:
            img = overlay(img, [tr["masks"][ref]], [(255, 200, 0)], alpha=0.08)
        ax[0, i].imshow(img); ax[1, i].imshow(frames[f])
        ax[0, i].set_title(f"{f / fps:.2f} s" + (" (event)" if d == 0 else ""), fontsize=10)
    for x in ax.ravel():
        x.axis("off")
    fig.suptitle(f"{job['cand_id']}  object: {job['prompt']}  (red = tracked mask; yellow = {'first' if job['kind'] == 'A' else 'last'} tracked location while the mask is absent)", fontsize=11)
    fig.tight_layout(); fig.savefig(Path(out_dir) / f"{job['cand_id']}.png", dpi=80); plt.close(fig)


def main():
    p = parser("pilot sheet")
    p.add_argument("--split", default="dev")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--prefer-val", action="store_true")
    p.add_argument("--raw", default="raw")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--no-figures", action="store_true")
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
        picks.append(ch.head(quota[key]).assign(stratum=key))
    sheet = pd.concat(picks).sample(frac=1, random_state=a.seed).reset_index(drop=True)
    pd_ = work_dir(cfg, "pilot")
    sheet["cand_id"] = [hashlib.sha1(f"{r.video_id}|{r.track}|{r.kind}|{r.t:.4f}".encode()).hexdigest()[:10] for r in sheet.itertuples()]
    assert sheet.cand_id.is_unique
    fig_dir = work_dir(cfg, "pilot", f"sheet_{a.split}")
    jobs = [dict(video_id=r.video_id, cand_id=r.cand_id, track=int(r.track), kind=r.kind, t=float(r.t), t_c=float(r.t_c), prompt=r.prompt,
                 video_path=V.loc[r.video_id, "video_path"]) for r in sheet.itertuples()]
    if not a.no_figures:
        for j_, _, err in pmap(partial(figure, cfg=cfg, raw=a.raw, out_dir=str(fig_dir)), jobs, a.workers, every=25):
            if err:
                print(f"FAILED {j_['cand_id']}\n{err}", flush=True)
    A = pd.DataFrame(dict(sheet_id=np.arange(1, len(sheet) + 1), video_id=sheet.video_id, cand_id=sheet.cand_id, kind=sheet.kind, t=sheet.t.round(2),
                          figure=[f"sheet_{a.split}/{c}.png" for c in sheet.cand_id], annotator="", human_cause="", human_time="",
                          human_object_ok="", human_confidence="", notes=""))
    B = A.sample(frac=0.2, random_state=a.seed).sort_values("sheet_id")
    key = sheet[["cand_id", "video_id", "track", "kind", "t", "t_c", "t_v", "prompt", "obj_id", "scene", "split", "subset", "stratum", "label"]].assign(
        generator=sheet.model, heuristic_cause=sheet.cause)
    for name, d in ((f"sheet_{a.split}.csv", A), (f"sheet_{a.split}_B.csv", B), (f"sheet_{a.split}_key.csv", key)):
        if (pd_ / name).exists():
            print("kept existing", pd_ / name)
        else:
            d.to_csv(pd_ / name, index=False); print("wrote", pd_ / name, len(d))
    print(sheet.stratum.value_counts().to_string())


if __name__ == "__main__":
    main()
