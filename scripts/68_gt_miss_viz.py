"""Expert events the tracker did not register (T06): one figure per event for human classification.

  python scripts/68_gt_miss_viz.py $S --split dev [--max 150] [--seed 0] [--workers N]

Cases: events of 61 (events_<split>.pkl) whose noun has a judged track but no same-kind visibility change within +-0.5 s
(stage 3 passed, stage 4 failed); --max draws a random sample. Nothing is classified automatically.
Figure: frames at t*-1, -0.5, 0, +0.5, +1 s, untouched (row 1) and with the masks (row 2) of EVERY judged same-noun track (one colour per track), then
per track: mask area, distance of the box centre from its position at t*, link score, and the number of same-noun
tracks alive. Dashed line = t*; bands = +-0.5 s and +-1 s. The expert sentence is shown in the title for the annotator
only (it is never a model input).
Writes <work>/pilot/gt_miss/<video>_<gt_idx>.png, gt_miss_review.csv (annotator A, all rows) and gt_miss_review_B.csv
(annotator B, a random 20%). Existing review files are never overwritten. Nothing here may be committed or uploaded.
cause vocabulary: tracked_elsewhere, morphing, identity_change, temporary_occlusion, label_mismatch, other.
"""
from __future__ import annotations
import textwrap
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from _common import parser, setup, videos, load_raw, pmap  # noqa: E402
from matter.config import work_dir  # noqa: E402
from matter.context import judged, gt_all_patterns  # noqa: E402
from matter.eval.rave import load_synonyms, norm_noun, parse_times  # noqa: E402
from matter.pilot_viz import TRACK_COLORS, strip  # noqa: E402

CAUSES = ["tracked_elsewhere", "morphing", "identity_change", "temporary_occlusion", "label_mismatch", "other"]


def sentence_of(S: pd.DataFrame, vid: str, t0: float, t1: float) -> str:
    for r in S[S.video_id == vid].itertuples():
        if any(abs(a - t0) < 1e-6 and abs(b - t1) < 1e-6 for a, b in parse_times(r.statement)):
            return r.statement
    return ""


def figure(job, cfg, raw, syn, out_dir):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matter.video import read_frames
    P = load_raw(cfg, raw, job["video_id"])
    frames, _, _, _ = read_frames(job["video_path"])
    fps, T, tracks = float(P["fps"]), int(P["n_native"]), P["tracks"]
    a_min = cfg["measure"].get("min_object_area", 0.001)
    grp = {syn.get(n, n) for n in job["nouns"]}
    ks = [k for k, t in enumerate(tracks) if judged(t) and syn.get(norm_noun(t["prompt"]), norm_noun(t["prompt"])) in grp]
    ts = min(int(round(job["t0"] * fps)), T - 1)
    tt = [int(np.clip(ts + d * fps, 0, min(T, len(frames)) - 1)) for d in (-1, -0.5, 0, 0.5, 1)]
    col = [tuple(c / 255 for c in TRACK_COLORS[i % len(TRACK_COLORS)]) for i in range(len(ks))]
    name = [f"{tracks[k]['prompt']}#{tracks[k]['obj_id']}" for k in ks]
    fh = 24 / 5 * frames[0].shape[0] / frames[0].shape[1]               # height of one frame at full column width (inches)
    fig = plt.figure(figsize=(26, 2 * fh + 8.5))
    outer = fig.add_gridspec(2, 1, height_ratios=[2 * fh + 0.4, 6.2], hspace=0.06)
    top, low = outer[0].subgridspec(2, 5, hspace=0.02, wspace=0.02), outer[1].subgridspec(4, 1, height_ratios=[1.2, 1, 0.7, 0.7], hspace=0.2)
    for i, f in enumerate(tt):                                          # untouched frame above, the same frame with masks below
        ax = fig.add_subplot(top[0, i]); ax.imshow(frames[f]); ax.axis("off")
        bx = fig.add_subplot(top[1, i]); bx.imshow(strip(frames, tracks, ks, [f], fps)[0]); bx.axis("off")
        ax.set_title(f"{f / fps:.2f} s" + ("  = t*" if i == 2 else f"  (t*{(-1, -0.5, 0, 0.5, 1)[i]:+g} s)"), fontsize=13, weight="bold" if i == 2 else "normal")
    x, h = np.arange(T) / fps, int(round(0.5 * fps))
    axs = [fig.add_subplot(low[r]) for r in range(4)]
    notes = []
    for c, k, n in zip(col, ks, name):
        t = tracks[k]; v = t["area"] >= a_min
        ar = np.where(v, t["area"], np.nan)
        axs[0].plot(x, 100 * ar, color=c, lw=1.8, label=n)
        b = t["box"]; ce = np.where(v[:, None], np.column_stack([b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2]), np.nan)
        seen = np.where(v)[0]
        if len(seen):
            r0 = seen[np.argmin(np.abs(seen - ts))]
            axs[1].plot(x, np.linalg.norm(ce - ce[r0], axis=1), color=c, lw=1.8)
            lo, hi = max(ts - h, 0), min(ts + h, T - 1)
            ratio = f"{ar[hi] / ar[lo]:.2f}" if v[lo] and v[hi] else "n/a"
            move = f"{np.linalg.norm(ce[hi] - ce[lo]):.3f}" if v[lo] and v[hi] else "n/a"
            notes.append(f"{n}: area(t*+0.5)/area(t*-0.5) = {ratio}, centre shift = {move}, visible {100 * v.mean():.0f}% of frames")
        ls = np.asarray(t.get("link_score", np.ones(T)), float)
        axs[2].plot(x, np.where(v, ls, np.nan), color=c, lw=1.8)
    axs[3].step(x, sum(((tracks[k]["area"] >= a_min).astype(int) for k in ks), np.zeros(T, int)), where="mid", color="#444", lw=1.6)
    for ax, lab in zip(axs, ("mask area (% of frame)", "box centre: distance\nfrom its place at t*", "link score", "same-noun\ntracks alive")):
        ax.axvspan(job["t0"] - 1, job["t1"] + 1, color="#000", alpha=0.04, lw=0); ax.axvspan(job["t0"] - 0.5, job["t1"] + 0.5, color="#000", alpha=0.07, lw=0)
        ax.axvline(job["t0"], color="#222", ls="--", lw=1)
        if job["t1"] > job["t0"]:
            ax.axvline(job["t1"], color="#222", ls=":", lw=1)
        ax.set_xlim(0, (T - 1) / fps); ax.set_ylabel(lab, fontsize=8); ax.grid(alpha=0.2); ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelbottom=ax is axs[-1])
    axs[0].set_ylim(bottom=0); axs[2].set_ylim(0, 1.08); axs[-1].set_xlabel("time (s)")
    axs[0].legend(loc="upper right", fontsize=8, ncol=min(len(ks), 6), frameon=False)
    what = "disappears (V1)" if job["kind"] == "V1" else "appears (V2)"
    fig.suptitle(f"{job['video_id']}  event {job['gt_idx']}  {'/'.join(job['nouns'])} {what}  t* = {job['t0']:.2f}" + (f"-{job['t1']:.2f}" if job["t1"] > job["t0"] else "")
                 + f" s  [{job['model']}]\n" + "\n".join(textwrap.wrap(job["sentence"], 170)), fontsize=14, y=0.955, va="bottom")
    fig.text(0.125, 0.07, "\n".join(notes[:6]), fontsize=11, family="monospace", va="top")
    f = Path(out_dir) / f"{job['video_id']}_{job['gt_idx']}.png"
    fig.savefig(f, dpi=80, bbox_inches="tight"); plt.close(fig)
    return f.name


def main():
    p = parser("expert events without a visibility change")
    p.add_argument("--split", default="dev", choices=["train", "val", "dev"])
    p.add_argument("--raw", default="raw")
    p.add_argument("--max", type=int, default=150)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    a, cfg = setup(p)
    E = pd.read_pickle(work_dir(cfg, "pilot") / f"events_{a.split}.pkl")
    V = videos(cfg).set_index("video_id")
    assert not (V.loc[E.video_id, "split"] == "test").any()
    M = E[E.s3_track & ~E.s4_change]
    M = M.sample(min(a.max, len(M)), random_state=a.seed)
    S = pd.read_pickle(Path(cfg["paths"]["work"]) / "statements_llm.pkl")
    S = S[S.video_id.isin(set(M.video_id)) & (S.llm_conservation == "yes")]
    g = gt_all_patterns(S, M.video_id)                   # the event index must still point at the same times
    for r in M.itertuples():
        assert g[r.video_id][r.gt_idx][:2] == (r.t0, r.t1), r.video_id
    syn = load_synonyms(Path("configs/rave_synonyms.yaml"))
    out = work_dir(cfg, "pilot", "gt_miss")
    jobs = [dict(r._asdict(), video_path=V.loc[r.video_id, "video_path"], sentence=sentence_of(S, r.video_id, r.t0, r.t1)) for r in M.itertuples()]
    done, failed = {}, 0
    for j, res, err in pmap(partial(figure, cfg=cfg, raw=a.raw, syn=syn, out_dir=str(out)), jobs, a.workers, every=25):
        if err:
            failed += 1; print(f"FAILED {j['video_id']}\n{err}", flush=True)
        else:
            done[(j["video_id"], j["gt_idx"])] = res
    R = pd.DataFrame([dict(video_id=j["video_id"], gt_idx=j["gt_idx"], noun="/".join(j["nouns"]), kind=j["kind"], t_star=j["t0"], figure=done[(j["video_id"], j["gt_idx"])],
                           cause="", note="", annotator="") for j in jobs if (j["video_id"], j["gt_idx"]) in done])
    for f, d in ((out / "gt_miss_review.csv", R), (out / "gt_miss_review_B.csv", R.sample(frac=0.2, random_state=a.seed).sort_index())):
        if f.exists():
            print("kept existing", f)
        else:
            d.to_csv(f, index=False)
    print(f"{len(done)} figures, {failed} failed -> {out}\ncause vocabulary: {', '.join(CAUSES)}")


if __name__ == "__main__":
    main()
