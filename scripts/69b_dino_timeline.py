"""DINOv2 identity time series of single cases (T15, GPU; seconds per case). A validity check BEFORE any full extraction:
does the appearance similarity drop at violations where the SAM mask survives, and stay flat in normal cases?

  python scripts/69b_dino_timeline.py $S --make-cases                     # 10 random GT-miss events + 10 random CN controls
  HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=<free> python scripts/69b_dino_timeline.py $S --cases work_v1b/pilot/gt_miss/cases.csv

Reference of a track (the same rule for violations and normals): the longest stretch >= 0.5 s of one visible run in which
the object is covered < 0.2 by other masks and its area is >= 0.5 x the median area of that run. It is NOT tied to the start
of the video and does not look at t*. Embedding = DINOv2 CLS of the tracked crop every 1/8 s.
Figure: frames around t* with the mask; patch similarity (mean reference patch vs patches of the frame at t*); time
series of visibility, area, shape (mask IoU with 1/8 s earlier), DINO similarity to the reference, RAFT flow under the mask.
Case selection is random (seed 0), not hand-picked. Output: <work>/pilot/dino_timeline/<case>.png, timelines.csv
(similarity before / after t*, for H2). No automatic verdict.
"""
from __future__ import annotations
import time
from pathlib import Path

import numpy as np
import pandas as pd

from _common import parser, setup, videos, load_raw  # noqa: E402
from matter.config import work_dir  # noqa: E402
from matter.context import _iou_cover, _union_at, _prepare  # noqa: E402
from matter.measure.existence import present_runs  # noqa: E402
from matter.perception.linking import _iou  # noqa: E402
from matter.pilot_viz import strip  # noqa: E402


def reference_segment(E, k: int):
    """(first, last) frame of the reference stretch of track k, or None."""
    tr, v = E.tracks[k], E.vis[k]
    others = [j for j in range(len(E.tracks)) if j != k and not (E.tracks[j]["prompt"] == tr["prompt"])]
    ok = np.zeros(E.T, bool)
    for s, e in present_runs(v):
        med = np.median(tr["area"][s:e])
        for t in range(s, e):
            m = tr["masks"].get(t)
            ok[t] = m is not None and tr["area"][t] >= 0.5 * med and _iou_cover(m, _union_at(E.tracks, others, t, E.shape)) < 0.2
        if e < E.T:
            ok[e] = False
    runs = [(e - s, s, e) for s0, e0 in present_runs(v) for s, e in [(s0 + a, s0 + b) for a, b in present_runs(ok[s0:e0])]]
    runs = [r for r in runs if r[0] >= 0.5 * E.fps]
    if not runs:
        return None
    _, s, e = max(runs, key=lambda r: (r[0], -r[1]))
    return s, e - 1


class Patches:
    """Patch tokens of whole frames with the model of DinoEmbedder."""

    def __init__(self, emb, width=560):
        self.e, self.w = emb, width

    def __call__(self, img):
        import cv2
        T = self.e.torch
        h = int(round(img.shape[0] * self.w / img.shape[1] / 14)) * 14
        x = cv2.resize(img, (self.w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
        with T.inference_mode():
            z = self.e.model(T.tensor(x).permute(2, 0, 1)[None].to(self.e.device)).last_hidden_state[0, 1:]
        return T.nn.functional.normalize(z, dim=-1).cpu().numpy().reshape(h // 14, self.w // 14, -1)


def timeline(E, frames, k, emb, crop):
    fps, tr = E.fps, E.tracks[k]
    grid = np.unique(np.round(np.arange(0, E.T / fps, 1 / 8) * fps).astype(int))
    grid = grid[grid < min(E.T, len(frames))]
    seg = reference_segment(E, k)
    use = [t for t in grid if E.vis[k][t]]
    cr = {t: crop(frames, t, tr["box"][t]) for t in use}
    use = [t for t in use if cr[t] is not None]
    sim = np.full(E.T, np.nan)
    if seg and use:
        Z = np.concatenate([emb.embed([cr[t] for t in use[i:i + 64]]) for i in range(0, len(use), 64)])
        ref = np.array([seg[0] <= t <= seg[1] for t in use])
        if ref.any():
            m = Z[ref].mean(0); m /= np.linalg.norm(m) + 1e-6
            sim[use] = Z @ m
    step = max(int(round(fps / 8)), 1)
    shape = np.array([_iou(tr["masks"].get(t), tr["masks"].get(t - step)) if t >= step and E.vis[k][t] and E.vis[k][t - step] else np.nan for t in range(E.T)])
    flow = np.full(E.T, np.nan)
    for t in use:
        fl, _, dt = E.flow_at(t)
        mg = E.mask_geo(tr["masks"][t]) if t in tr["masks"] else None
        if fl is not None and mg is not None and mg.any():
            flow[t] = np.linalg.norm(fl[mg].mean(0)) / dt * fps / E.G[1]
    return seg, sim, shape, flow


def figure(c, E, frames, k, seg, sim, shape, flow, patches, out):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matter.perception.linking import _iou  # noqa: F401
    fps, T, tr = E.fps, E.T, E.tracks[k]
    ts = int(np.clip(round(c.t * fps), 0, min(T, len(frames)) - 1))
    tt = [int(np.clip(ts + round(d * fps), 0, min(T, len(frames)) - 1)) for d in (-1, -0.5, 0, 0.5, 1)]
    fig = plt.figure(figsize=(21, 12))
    gs = fig.add_gridspec(6, 6, height_ratios=[2.8, .5, 1, 1, 1.3, 1], hspace=0.28, wspace=0.04)
    for i, (f, img) in enumerate(zip(tt, strip(frames, E.tracks, [k], tt, fps))):
        ax = fig.add_subplot(gs[0, i]); ax.imshow(img); ax.axis("off"); ax.set_title(f"{f / fps:.2f} s" + (" = t*" if i == 2 else ""), fontsize=10)
    ax = fig.add_subplot(gs[0, 5]); ax.axis("off"); ax.set_title("patch similarity to the reference at t*", fontsize=10)
    if seg and patches is not None:
        import cv2
        refs = []
        for f in np.unique(np.linspace(seg[0], seg[1], 4).astype(int)):
            z = patches(frames[f]); m = tr["masks"].get(int(f))
            if m is not None:
                g = cv2.resize(m.astype(np.float32), z.shape[1::-1], interpolation=cv2.INTER_AREA) > 0.5
                if not g.any():
                    b = tr["box"][int(f)]; g[min(int((b[1] + b[3] / 2) * z.shape[0]), z.shape[0] - 1), min(int((b[0] + b[2] / 2) * z.shape[1]), z.shape[1] - 1)] = True
                refs.append(z[g])
        if refs:
            r = np.concatenate(refs).mean(0); r /= np.linalg.norm(r) + 1e-6
            im = ax.imshow(patches(frames[ts]) @ r, cmap="viridis", vmin=0, vmax=1); fig.colorbar(im, ax=ax, fraction=0.03)
    x = np.arange(T) / fps
    axs = [fig.add_subplot(gs[r, :]) for r in range(1, 6)]
    axs[0].fill_between(x, 0, E.vis[k].astype(float), step="mid", color="#2a6fbb", alpha=0.6, lw=0); axs[0].set_yticks([])
    axs[1].plot(x, 100 * np.where(E.vis[k], tr["area"], np.nan), color="#2a6fbb", lw=1.8)
    for ax, y in ((axs[2], shape), (axs[3], sim), (axs[4], flow)):
        g = np.isfinite(y); ax.plot(x[g], y[g], color="#2a6fbb", lw=1.6, marker="." if ax is axs[3] else None)
    for ax, lab in zip(axs, ("visible", "area (%)", "shape: IoU with\n1/8 s earlier", "DINO similarity\nto reference", "RAFT speed\n(widths / s)")):
        ax.axvline(c.t, color="#222", ls="--", lw=1); ax.axvspan(c.t - .5, c.t + .5, color="#000", alpha=0.06, lw=0)
        if seg:
            ax.axvspan(seg[0] / fps, seg[1] / fps, color="#2f8f5b", alpha=0.10, lw=0)
        ax.set_xlim(0, (T - 1) / fps); ax.set_ylabel(lab, fontsize=8); ax.grid(alpha=0.2); ax.spines[["top", "right"]].set_visible(False); ax.tick_params(labelbottom=ax is axs[-1])
    axs[2].set_ylim(0, 1.03); axs[3].set_ylim(min(0.2, np.nanmin(sim) if np.isfinite(sim).any() else 0.2), 1.03); axs[-1].set_xlabel("time (s); green band = reference segment, dashed = t*")
    fig.suptitle(f"{c.case}  [{c.type}]  {c.video_id}  {tr['prompt']}#{tr['obj_id']}  t* = {c.t:.2f} s", fontsize=12, y=0.93)
    fig.savefig(out, dpi=85, bbox_inches="tight"); plt.close(fig)


def make_cases(pd_, split, seed=0) -> pd.DataFrame:
    O = pd.read_pickle(pd_ / f"oracle_{split}.pkl"); O = O[O.ref_missing == 0]
    R = pd.read_csv(pd_ / "gt_miss" / "gt_miss_review.csv")
    v = O[O.label == "violation"].merge(R[["video_id", "gt_idx"]], on=["video_id", "gt_idx"])
    parts = [v.sample(min(10, len(v)), random_state=seed).assign(type="violation_gt_miss"),
             O[O.neg_type == "cn_easy"].sample(5, random_state=seed).assign(type="normal_random_time"),
             O[O.neg_type == "cn_hard"].sample(5, random_state=seed).assign(type="normal_transition")]
    C = pd.concat(parts)[["type", "video_id", "track", "t", "direction"]].reset_index(drop=True)
    C.insert(0, "case", [f"{i:02d}" for i in range(len(C))])
    return C


def main():
    p = parser("DINO identity timelines")
    p.add_argument("--split", default="dev"); p.add_argument("--raw", default="raw")
    p.add_argument("--cases", default=None); p.add_argument("--make-cases", action="store_true"); p.add_argument("--fake", action="store_true")
    a, cfg = setup(p)
    pd_ = work_dir(cfg, "pilot")
    cf = Path(a.cases) if a.cases else pd_ / "gt_miss" / "cases.csv"
    if a.make_cases:
        assert not cf.exists(), f"{cf} exists"
        C = make_cases(pd_, a.split); C.to_csv(cf, index=False); print(C.to_string()); return
    import importlib.util
    sp = importlib.util.spec_from_file_location("d69", Path(__file__).with_name("69_dino_context.py")); d69 = importlib.util.module_from_spec(sp); sp.loader.exec_module(d69)
    from matter.video import read_frames
    if a.fake:
        emb, patches = d69._Fake(), None
    else:
        from matter.perception.reid import DinoEmbedder
        emb = DinoEmbedder(cfg); patches = Patches(emb)
    C = pd.read_csv(cf, dtype={"case": str}); V = videos(cfg).set_index("video_id")
    assert not (V.loc[C.video_id, "split"] == "test").any()
    out = work_dir(cfg, "pilot", "dino_timeline"); rows, t0 = [], time.time()
    for c in C.itertuples():
        P = load_raw(cfg, a.raw, c.video_id); E = _prepare(P, cfg)
        frames, _, _, _ = read_frames(V.loc[c.video_id, "video_path"])
        k = int(c.track)
        seg, sim, shape, flow = timeline(E, frames, k, emb, d69.crop)
        figure(c, E, frames, k, seg, sim, shape, flow, patches, out / f"{c.case}_{c.type}.png")
        x = np.arange(E.T) / E.fps
        pre, post = sim[(x >= c.t - 1) & (x < c.t)], sim[(x >= c.t) & (x < c.t + 1)]
        rows.append(dict(case=c.case, type=c.type, video_id=c.video_id, ref_start=seg[0] / E.fps if seg else np.nan, ref_end=seg[1] / E.fps if seg else np.nan,
                         sim_pre=np.nanmean(pre) if np.isfinite(pre).any() else np.nan, sim_post=np.nanmean(post) if np.isfinite(post).any() else np.nan,
                         sim_post_min=np.nanmin(post) if np.isfinite(post).any() else np.nan, human_valid="", note=""))
        print(c.case, c.type, f"{time.time() - t0:.0f}s", flush=True)
    f = out / "timelines.csv"
    D = pd.DataFrame(rows); D.to_csv(f if not f.exists() else out / "timelines_rerun.csv", index=False)
    print(D.drop(columns=["human_valid", "note"]).round(3).to_string())


if __name__ == "__main__":
    main()
