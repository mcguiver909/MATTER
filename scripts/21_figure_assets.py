"""Image assets for the method figure (v3.16): the intermediate outputs of one video, so the overview figure can
show what each frozen model actually produced (KAIST/Interspeech-style pipeline figure).

  python scripts/21_figure_assets.py $S --find coffee,jar            # list candidate videos (caption words)
  python scripts/21_figure_assets.py $S --only <video_id> --t 2,5,7  # export assets at these seconds

Per chosen time (nearest measured frame) in work/figure_assets/<video_id>/:
  frame_<t>.png   the video frame
  sam_<t>.png     SAM 3.1 masks: liquid blue fill, rigid orange fill, containers green outline, other objects gray
  depth_<t>.png   MoGe-3 depth (z of the point map, near = bright, invalid = black)
  flow_<t>.png    RAFT optical flow to the next measured frame (hue = direction, brightness = speed)
and series.png / series.pdf: the measured quantity q(t) of each audited object (gaps = Unknown).
Uses only the stored perception output (work/raw) and measurement (work/series); no GPU."""
import numpy as np
from _common import parser, setup, videos, work_dir, wd
from matter.pipeline import load, _legacy_tracks
from matter.perception.prompts import CONTAINERS, NOUN2MAT

p = parser(__doc__)
p.add_argument("--find", default=None, help="comma-separated words that must all appear in the caption")
p.add_argument("--only", default=None, help="video_id (or a unique prefix)")
p.add_argument("--t", default=None, help="comma-separated seconds (default: 3 evenly spaced)")
p.add_argument("--raw", default="raw")
p.add_argument("--series", default="series")
a, cfg = setup(p)

import cv2  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

V = videos(cfg)
raw_dir, ser_dir = work_dir(cfg, a.raw), work_dir(cfg, a.series)


def raw_file(vid):
    return next((g for g in (raw_dir / f"{vid}.pkl.gz", raw_dir / f"{vid}.pkl") if g.exists()), None)


if a.find:
    words = [w.strip().lower() for w in a.find.split(",") if w.strip()]
    cap = V.caption.fillna("").str.lower()
    hit = V[np.logical_and.reduce([cap.str.contains(w, regex=False) for w in words])]
    for r in hit.itertuples():
        print(f"{r.video_id}  {r.subset:5s} {r.split:5s} {getattr(r, 'model', '')!s:14s} raw={'y' if raw_file(r.video_id) else 'n'}  "
              f"{str(r.caption)[:90]}")
    print(len(hit), "videos")
    raise SystemExit


def depth_vis(points, valid):
    z = points[..., 2].astype(float)
    ok = valid & np.isfinite(z) & (z > 0)
    out = np.zeros(z.shape + (3,), np.uint8)
    if ok.any():
        lo, hi = np.percentile(z[ok], [2, 98])
        n = np.clip((hi - z) / max(hi - lo, 1e-6), 0, 1)                 # near = bright
        col = (plt.get_cmap("magma")(n)[..., :3] * 255).astype(np.uint8)
        out[ok] = col[ok]
    return out


def flow_vis(flow):
    f = flow.astype(float)
    mag, ang = cv2.cartToPolar(f[..., 0], f[..., 1])
    hsv = np.zeros(f.shape[:2] + (3,), np.uint8)
    hsv[..., 0] = (ang * 90 / np.pi).astype(np.uint8)
    hsv[..., 1] = 255
    hsv[..., 2] = np.clip(mag / max(np.percentile(mag, 99), 1e-6) * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def sam_vis(frame, P, t_native, material):
    img = frame.copy()
    H, W = img.shape[:2]
    for k, tr in enumerate(P["tracks"]):
        m = tr["masks"].get(int(t_native))
        if m is None or not m.any():
            continue
        m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
        name, mat = tr["prompt"], material.get(k, "unknown")
        if name in CONTAINERS:
            cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, cs, -1, (40, 170, 80), 3)
            continue
        col = {"liquid": (47, 111, 219), "rigid": (235, 140, 40)}.get(mat, (150, 150, 150))
        img[m] = (img[m] * 0.45 + np.array(col) * 0.55).astype(np.uint8)
    return img


if not a.only:
    raise SystemExit("give --only <video_id> (use --find to list candidates)")
vid = next((v for v in V.video_id if v.startswith(a.only)), None)
if vid is None or raw_file(vid) is None:
    raise SystemExit(f"{a.only}: not in the video table or no raw perception output")
P = load(raw_file(vid))
if "tracks" not in P:
    P["tracks"] = _legacy_tracks(P, cfg)
row = V.set_index("video_id").loc[vid]
S_idx = np.asarray(P["frame_idx"])
ts = np.asarray(P["times"], float)
material = {k: P["prompts"]["material"].get(tr["prompt"], NOUN2MAT.get(tr["prompt"], "unknown"))
            for k, tr in enumerate(P["tracks"])}
want = [float(x) for x in a.t.split(",")] if a.t else list(np.linspace(ts[0], ts[-1], 3))
out = wd(cfg, "figure_assets", vid)
capv = cv2.VideoCapture(str(row["video_path"]))
for t in want:
    i = int(np.argmin(np.abs(ts - t)))
    capv.set(cv2.CAP_PROP_POS_FRAMES, int(S_idx[i]))
    ok, fr = capv.read()
    if not ok:
        print("could not read frame at", t)
        continue
    fr = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
    H, W = fr.shape[:2]
    tag = f"{ts[i]:.1f}s"
    plt.imsave(out / f"frame_{tag}.png", fr)
    plt.imsave(out / f"sam_{tag}.png", sam_vis(fr, P, S_idx[i], material))
    plt.imsave(out / f"depth_{tag}.png", cv2.resize(depth_vis(P["points"][i], P["valid"][i]), (W, H),
                                                    interpolation=cv2.INTER_NEAREST))
    if i < len(P["flows"]):
        plt.imsave(out / f"flow_{tag}.png", cv2.resize(flow_vis(P["flows"][i]), (W, H)))
    print(f"t={tag}: frame, sam, depth, flow")
capv.release()

sf = ser_dir / f"{vid}.pkl"
if sf.exists():
    d = load(sf)
    objs = [o for o in d["objs"] if np.isfinite(o.q).sum() >= 3]
    fig, ax = plt.subplots(figsize=(4.0, 2.2))
    for o in objs:
        q = np.asarray(o.q, float)
        ref = np.nanmedian(q[:max(3, len(q) // 5)])
        y = q / ref if o.material in ("rigid", "liquid_surface") and ref > 0 else q
        ax.plot(o.t, y, lw=1.6, label=f"{o.obj} ({o.material})")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("q (relative for size / area)")
    ax.legend(fontsize=7, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "series.png", dpi=200)
    fig.savefig(out / "series.pdf")
    print("series:", [o.obj for o in objs])
print("->", out, "|", str(row.get("caption", ""))[:100])
