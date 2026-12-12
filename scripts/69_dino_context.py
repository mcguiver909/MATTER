"""DINOv2 identity context for pilot candidates (GPU on the server; CPU-mockable). Extension of the base pilot:
adds per-candidate appearance features so 64 can compare base35 / +raft / +dino / +raft+dino on identical candidates.

  python scripts/69_dino_context.py $S --split dev [--raw raw] [--limit N] [--simmaps]

Per candidate (from <work>/pilot/candidates_<split>.pkl):
  template   = mean DINOv2 CLS embedding of the object's crops at its last 3 visible AND unoccluded frames (<20% of
               its mask covered by other masks; D/R) or first 3 unoccluded frames (A) - so a hand half over the object
               does not contaminate the template
  dino_sim_post_mean / _max = cosine(template, crop at the last box) over frames t .. t+W_a (every 2nd frame):
               high = the object is still there (tracker miss / occluder looks alike), low = gone or covered
  dino_sim_pre    = (A only) max cosine(template, crop at the first box over the second BEFORE t): the object was
               already there -> tracker initialisation, not an appearance
  dino_sim_reloc  = cosine(template, first crop of a same-noun track starting within W_a) — relocation / ID switch
  dino_sim_same_noun = max cosine(template, crops of other same-noun tracks alive at t) — instance identity
  dino_drift_pre  = 1 - cosine(crop at last visible frame, crop 1 s earlier) — appearance change before the event
  dino_missing    = 1 if no template crop could be made
Writes <work>/pilot/candidates_<split>_dino.pkl (keys video_id, track, kind, t + the six features) and, with --simmaps,
<work>/pilot/dino_simmaps_<split>.npz (16x16 patch cosine map of the frame at t+W_a/2 vs the template; for 67 cards).
Cost: ~12 crops per candidate; dinov2-small on one GPU ~ hundreds of crops/s (estimate, unverified).
Requires HF_HUB_OFFLINE=1 if the token is expired (model is cached).
"""
from __future__ import annotations
import gzip
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from _common import parser, setup, videos  # noqa: E402
from matter.config import work_dir  # noqa: E402
from matter.pilot import DINO_FEATURES  # noqa: E402


class _Fake:
    """CPU stand-in used by tests: embedding = normalised mean colour + crop size."""
    hidden = 4

    def embed(self, crops):
        if not crops:
            return np.zeros((0, 4), np.float32)
        v = np.array([[*c.reshape(-1, 3).mean(0) / 255.0, min(c.shape[0] * c.shape[1] / 4096, 1.0)] for c in crops], np.float32)
        return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-6)

    def embed_patches(self, img):
        return None


def crop(frames, t, box, pad=0.15):
    H, W = frames.shape[1:3]
    x, y, w, h = box
    if not np.all(np.isfinite([x, y, w, h])):
        return None
    x0, y0 = int(max((x - pad * w) * W, 0)), int(max((y - pad * h) * H, 0))
    x1, y1 = int(min((x + w * (1 + pad)) * W, W)), int(min((y + h * (1 + pad)) * H, H))
    return frames[t, y0:y1, x0:x1] if (x1 - x0 >= 8 and y1 - y0 >= 8) else None


def _covered(tracks, k, f):
    """fraction of track k's mask at frame f covered by any other mask."""
    m = tracks[k]["masks"].get(f)
    if m is None or not m.any():
        return 1.0
    u = np.zeros(m.shape, bool)
    for j, o in enumerate(tracks):
        if j != k:
            om = o["masks"].get(f)
            if om is not None and om.shape == m.shape:
                u |= om
    return float((m & u).sum() / m.sum())


def dino_features(P, frames, cands: pd.DataFrame, emb, W_a=1.0, follow=False):
    """follow (oracle rows): the object may still be tracked after t, so the 'post' crops use the tracked box of each frame
    when it exists and the last reference box otherwise; candidate rows (D = run end) always use the last box."""
    fps, T = float(P["fps"]), int(P["n_native"])
    tracks = P["tracks"]
    wa = int(round(W_a * fps))
    rows = []
    for c in cands.itertuples():
        k = int(c.track); tr = tracks[k]
        t = int(round(c.t * fps))
        vis = np.where(tr["area"] > 0)[0]
        pool = [f for f in vis if f < t] if c.kind != "A" else [f for f in vis if f >= t]
        unocc = [f for f in pool if _covered(tracks, k, f) < 0.2]
        ref = (unocc[-3:] if c.kind != "A" else unocc[:3]) or (pool[-3:] if c.kind != "A" else pool[:3])
        tmpl_crops = [x for x in (crop(frames, f, tr["box"][f]) for f in ref) if x is not None]
        out = dict(**({"row_id": c.row_id} if hasattr(c, "row_id") else {}), video_id=c.video_id, track=int(c.track), kind=c.kind, t=c.t, **{f: 0.0 for f in DINO_FEATURES})
        if not tmpl_crops:
            out["dino_missing"] = 1.0
            rows.append(out); continue
        last_box = tr["box"][ref[-1]]
        post_crops = [x for x in (crop(frames, f, tr["box"][f] if follow and tr["area"][f] > 0 else last_box) for f in range(t, min(T, t + wa), 2)) if x is not None] if c.kind != "A" else []
        first_box = tr["box"][ref[0]] if c.kind == "A" else None
        pre_crops_A = [x for x in (crop(frames, f, tr["box"][f] if follow and tr["area"][f] > 0 else first_box) for f in range(max(0, t - wa), t, 2)) if x is not None] if c.kind == "A" else []
        pre_crop = crop(frames, max(0, ref[-1] - int(fps)), tr["box"][max(0, ref[-1] - int(fps))]) if (c.kind != "A" and tr["area"][max(0, ref[-1] - int(fps))] > 0) else None
        same = [j for j, o in enumerate(tracks) if j != int(c.track) and o["prompt"] == tr["prompt"]]
        reloc_crops, alive_crops = [], []
        for j in same:
            o = tracks[j]
            starts = np.where((o["area"] > 0) & np.concatenate([[True], o["area"][:-1] <= 0]))[0]
            for s_ in starts:
                if t <= s_ < min(T, t + wa):
                    x = crop(frames, s_, o["box"][s_])
                    if x is not None:
                        reloc_crops.append(x)
            if o["area"][min(t, T - 1)] > 0:
                x = crop(frames, min(t, T - 1), o["box"][min(t, T - 1)])
                if x is not None:
                    alive_crops.append(x)
        allc = tmpl_crops + post_crops + pre_crops_A + ([pre_crop] if pre_crop is not None else []) + reloc_crops + alive_crops
        E = emb.embed(allc)
        n_t = len(tmpl_crops); tmpl = E[:n_t].mean(0); tmpl /= (np.linalg.norm(tmpl) + 1e-6)
        i = n_t
        if post_crops:
            sims = E[i:i + len(post_crops)] @ tmpl; i += len(post_crops)
            out["dino_sim_post_mean"], out["dino_sim_post_max"] = float(sims.mean()), float(sims.max())
        if pre_crops_A:
            out["dino_sim_pre"] = float((E[i:i + len(pre_crops_A)] @ tmpl).max()); i += len(pre_crops_A)
        if pre_crop is not None:
            out["dino_drift_pre"] = float(1 - E[i] @ tmpl); i += 1
        if reloc_crops:
            out["dino_sim_reloc"] = float((E[i:i + len(reloc_crops)] @ tmpl).max()); i += len(reloc_crops)
        if alive_crops:
            out["dino_sim_same_noun"] = float((E[i:i + len(alive_crops)] @ tmpl).max()); i += len(alive_crops)
        rows.append(out)
    return rows


def main():
    p = parser("dino context")
    p.add_argument("--split", default="dev"); p.add_argument("--raw", default="raw"); p.add_argument("--limit", type=int, default=0)
    p.add_argument("--simmaps", action="store_true"); p.add_argument("--fake", action="store_true", help="CPU stand-in (tests only)")
    p.add_argument("--table", default="candidates", help="candidates | oracle (70)")
    a, cfg = setup(p)
    from matter.video import read_frames
    pd_ = work_dir(cfg, "pilot")
    C = pd.read_pickle(pd_ / f"{a.table}_{a.split}.pkl")
    orc = a.table.startswith("oracle")
    if orc:
        C = C[C.ref_missing == 0]
    assert not (C.split == "test").any()
    V = videos(cfg).set_index("video_id")
    if a.fake:
        emb = _Fake()
    else:
        from matter.perception.reid import DinoEmbedder
        emb = DinoEmbedder(cfg)
    vids = list(C.video_id.unique())[: a.limit or None]
    rows, t0 = [], time.time()
    for i, vid in enumerate(vids):
        with gzip.open(work_dir(cfg, a.raw) / f"{vid}.pkl.gz", "rb") as f:
            P = pickle.load(f)
        frames, _, _, _ = read_frames(V.loc[vid, "video_path"])
        rows += dino_features(P, frames, C[C.video_id == vid], emb, follow=orc)
        if (i + 1) % 25 == 0:
            print(f"{i + 1}/{len(vids)} videos, {time.time() - t0:.0f}s", flush=True)
    D = pd.DataFrame(rows)
    D.to_pickle(pd_ / f"{a.table}_{a.split}_dino{'_fake' if a.fake else ''}.pkl")
    print(f"{len(D)} candidates, dino_missing {D.dino_missing.mean():.2%}, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
