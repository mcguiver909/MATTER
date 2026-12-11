"""Look at held existence candidates on the real frames (12/11). CPU, val only, minutes.

For each selected candidate one PNG card:
  row 1  frames t-2 .. t+2 around the candidate (native frames from the video) with the object's SAM mask outline
         (green) and every other tracked mask (red); the object's last / first box dashed
  row 2  MoGe depth at the nearest geometry frames (same columns), object box drawn, median depth of the object
         region and of the overlapping mask printed
  row 3  RAFT flow at those frames as arrows (sub-sampled), magnitude in colour
  title  video id, object, kind, time, v1b reason (and the v2geo reason / occ3d tag when work_v2geo/series exists)

Selection (--select):
  missed   held candidates on P videos within ±1 s of an expert time (the likely missed violations; default)
  cn_held  held candidates on CN videos (what would come in as false alarms if the hold were lifted)
  verified verified candidates on P videos (sanity: what passes today)
  python scripts/51_hold_cards.py $S --work work_v1b --select missed --n 24
Output: <work>/results/cards_hold/<select>/*.png and index.csv. Reads only train/val.
"""
from __future__ import annotations
import gzip
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from _common import parser, setup, videos, EVAL_SUBSETS


def load_raw(path):
    with gzip.open(path, "rb") as g:
        return pickle.load(g)


def frames_at(video_path, idx):
    import cv2
    cap = cv2.VideoCapture(str(video_path))
    want, out, i = set(int(x) for x in idx), {}, 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i in want:
            out[i] = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        i += 1
    cap.release()
    return out


def outline(ax, mask, shape, color, ls="-"):
    import cv2
    if mask is None:
        return
    m = cv2.resize(mask.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cs:
        c = c.reshape(-1, 2)
        ax.plot(np.r_[c[:, 0], c[0, 0]], np.r_[c[:, 1], c[0, 1]], color=color, lw=1.2, ls=ls)


def card(out_png, title, frames, t_list, obj_mask, other_masks, P, S_idx, box_last, fshape):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    H, W = fshape
    G = tuple(P.get("geo_shape") or P["points"][0].shape[:2])
    S = np.asarray(S_idx)
    n = len(t_list)
    fig, axes = plt.subplots(3, n, figsize=(3.2 * n, 8.4))
    for c, t in enumerate(t_list):
        ax = axes[0, c]
        f = frames.get(t)
        ax.imshow(f if f is not None else np.zeros((H, W, 3), np.uint8))
        outline(ax, obj_mask.get(t), (H, W), "lime")
        for om in other_masks:
            outline(ax, om.get(t), (H, W), "red")
        if box_last is not None:
            x, y, w, h = box_last
            ax.add_patch(plt.Rectangle((x * W, y * H), w * W, h * H, fill=False, ec="yellow", ls="--", lw=1.2))
        ax.set_title(f"t={t} ({t / P['fps']:.2f}s)", fontsize=8)
        ax.axis("off")
        i = int(np.argmin(np.abs(S - t))) if len(S) else None
        ax = axes[1, c]
        if i is not None and abs(S[i] - t) <= 6:
            z = P["points"][i][..., 2].astype(np.float32)
            v = P["valid"][i] & np.isfinite(z) & (z > 0)
            zz = np.where(v, z, np.nan)
            ax.imshow(zz, cmap="viridis")
            if box_last is not None:
                x, y, w, h = box_last
                gy, gx = G
                sel = np.zeros(G, bool)
                sel[int(y * gy):int((y + h) * gy) + 1, int(x * gx):int((x + w) * gx) + 1] = True
                zo = zz[sel & v]
                ax.add_patch(plt.Rectangle((x * gx, y * gy), w * gx, h * gy, fill=False, ec="yellow", ls="--", lw=1))
                ax.set_title(f"depth (geo frame {int(S[i])}) obj-box med {np.nanmedian(zo) if zo.size else np.nan:.2f}",
                             fontsize=7)
        else:
            ax.set_title("no geometry frame near", fontsize=7)
        ax.axis("off")
        ax = axes[2, c]
        if i is not None and i < len(P["flows"]) and abs(S[i] - t) <= 6:
            fl = P["flows"][i].astype(np.float32)
            mag = np.hypot(fl[..., 0], fl[..., 1])
            ax.imshow(mag, cmap="magma")
            st = max(1, G[0] // 16)
            yy, xx = np.mgrid[0:G[0]:st, 0:G[1]:st]
            ax.quiver(xx, yy, fl[::st, ::st, 0], -fl[::st, ::st, 1], color="white", scale=200, width=0.003)
            ax.set_title(f"flow {int(S[i])}->{int(S[i + 1]) if i + 1 < len(S) else '?'}  max {mag.max():.1f}px", fontsize=7)
        else:
            ax.set_title("no flow near", fontsize=7)
        ax.axis("off")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


def main():
    p = parser(__doc__)
    p.add_argument("--work", default="work_v1b")
    p.add_argument("--select", default="missed", choices=["missed", "cn_held", "verified"])
    p.add_argument("--n", type=int, default=24)
    p.add_argument("--seed", type=int, default=0)
    a, cfg = setup(p)
    from matter.pipeline import load
    from matter.eval import rave as RV
    W = Path(a.work)
    V = videos(cfg)
    V = V[V.subset.isin(EVAL_SUBSETS) & (V.split == "val")]
    sub = "CN" if a.select == "cn_held" else "P"
    V = V[V.subset == sub]
    gts = {}
    if a.select == "missed":
        S_ = pd.read_pickle(Path(cfg["paths"]["work"]) / "statements_llm.pkl")
        gts = RV.gt_from_statements(S_, V.video_id.tolist())
        V = V[V.video_id.isin(gts)]
    cand = []
    for r in V.itertuples():
        f = W / "series" / f"{r.video_id}.pkl"
        if not f.exists():
            continue
        d = load(f)
        for o in d["objs"]:
            for x in o.disc:
                if x.kind not in ("vanish", "appear"):
                    continue
                held = not x.verified
                if a.select == "verified" and held:
                    continue
                if a.select != "verified" and not held:
                    continue
                if a.select == "missed" and not any(a0 - 1.0 <= x.t <= b0 + 1.0 for a0, b0, *_ in gts[r.video_id]):
                    continue
                cand.append(dict(video_id=r.video_id, video_path=r.video_path, obj=o.obj, kind=x.kind, t=float(x.t),
                                 reason=getattr(x, "reason", ""), c_meas=float(x.c_meas), fps=None))
    C = pd.DataFrame(cand)
    print(f"{a.select}: {len(C)} candidates on {C.video_id.nunique() if len(C) else 0} val {sub} videos")
    if not len(C):
        return
    C = C.sample(min(a.n, len(C)), random_state=a.seed).sort_values(["video_id", "t"])
    out = W / "results" / "cards_hold" / a.select
    out.mkdir(parents=True, exist_ok=True)
    v2 = Path("work_v2geo") / "series"
    rows = []
    for vid, grp in C.groupby("video_id"):
        P = load_raw(W / "raw" / f"{vid}.pkl.gz")
        fps = P["fps"]
        tracks = P["tracks"]
        v2reason = {}
        if (v2 / f"{vid}.pkl").exists():
            d2 = load(v2 / f"{vid}.pkl")
            v2reason = {(o.obj, x.kind, round(x.t, 2)): getattr(x, "reason", "") for o in d2["objs"] for x in o.disc}
        for r in grp.itertuples():
            name, oid = r.obj.split("#")
            k = next((j for j, tr in enumerate(tracks) if tr["prompt"] == name and str(tr["obj_id"]) == oid), None)
            if k is None:
                continue
            t0 = int(round(r.t * fps))
            ts = [max(0, min(P["n_native"] - 1, t0 + dt)) for dt in (-4, -2, 0, 2, 4)]
            fr = frames_at(r.video_path, ts)
            tr = tracks[k]
            box_last = tr["box"][t0] if 0 <= t0 < len(tr["box"]) else None
            others = [tracks[j]["masks"] for j in range(len(tracks)) if j != k]
            r2 = v2reason.get((r.obj, r.kind, round(r.t, 2)), "")
            title = f"{vid}  {r.obj}  {r.kind} @ {r.t:.2f}s   v1b: {r.reason}   v2geo: {r2 or 'n/a'}"
            if a.select == "missed":
                title += f"   expert: {'; '.join(f'{a0:.1f}-{b0:.1f}' for a0, b0, *_ in gts[vid])}"
            png = out / f"{vid}_{name}{oid}_{r.kind}_{r.t:.2f}.png"
            card(png, title, fr, ts, tr["masks"], others, P, P["frame_idx"], box_last, P["frame_shape"])
            rows.append(dict(video_id=vid, obj=r.obj, kind=r.kind, t=r.t, v1b_reason=r.reason, v2geo_reason=r2,
                             png=str(png)))
            print(".", end="", flush=True)
    pd.DataFrame(rows).to_csv(out / "index.csv", index=False)
    print(f"\n{len(rows)} cards -> {out}")


if __name__ == "__main__":
    main()
