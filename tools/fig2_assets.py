"""Figure asset export (12/09): images of one video's stored perception output for Fig. 2.

  cd ~/ghj/matter && source ~/ghj/env.sh
  python tools/fig2_assets.py $S --video T1_06164 --times 4.4 4.6

Writes work/results/fig2/: frame_<t>.png (video frame), sam_<t>.png (SAM 3.1 masks of the audited objects, the
first --focus prompt highlighted), depth_<t>.png (MoGe-3 depth), flow_<t>.png (RAFT flow) and presence.csv
(per-frame presence of every track). Everything comes from work/raw/<video_id>.pkl.gz and the video file;
nothing is drawn by hand."""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd() / "scripts"))
import numpy as np
import pandas as pd
import cv2
from _common import parser, setup, videos, work_dir
from matter.pipeline import load

COLORS = [(46, 204, 113), (52, 152, 219), (155, 89, 182), (241, 196, 15), (230, 126, 34), (26, 188, 156)]


def frame_at(path, idx):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
    ok, fr = cap.read()
    cap.release()
    return fr if ok else None


def flow_rgb(f):
    f = np.asarray(f, np.float32)
    mag, ang = cv2.cartToPolar(f[..., 0], f[..., 1])
    hsv = np.zeros(f.shape[:2] + (3,), np.uint8)
    hsv[..., 0] = (ang * 180 / np.pi / 2).astype(np.uint8)
    hsv[..., 1] = 255
    hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def main():
    p = parser(__doc__)
    p.add_argument("--video", required=True)
    p.add_argument("--times", nargs="+", type=float, default=[4.0, 5.0])
    p.add_argument("--focus", default="ball")
    p.add_argument("--width", type=int, default=480)
    a, cfg = setup(p)
    V = videos(cfg).set_index("video_id")
    row = V.loc[a.video]
    raw = next(f for f in (work_dir(cfg, "raw") / f"{a.video}.pkl.gz", work_dir(cfg, "raw") / f"{a.video}.pkl") if f.exists())
    P = load(raw)
    out = work_dir(cfg, "results", "fig2")
    out.mkdir(parents=True, exist_ok=True)
    fps, T = float(P["fps"]), int(P["n_native"])
    tracks = [t for t in P["tracks"] if t["prompt"] not in ("hand",)]
    print("prompts:", P["prompts"].get("objects"), "| tracks:", [(t["obj_id"], t["prompt"]) for t in tracks])
    pres = pd.DataFrame({f"{t['prompt']}#{t['obj_id']}": (np.asarray(t["area"]) > 0).astype(int) for t in tracks})
    pres.insert(0, "t", np.arange(len(pres)) / fps)
    pres.to_csv(out / "presence.csv", index=False)
    for ts in a.times:
        k = min(T - 1, int(round(ts * fps)))
        fr = frame_at(row["video_path"], k)
        H, W = fr.shape[:2]
        scale = a.width / W
        cv2.imwrite(str(out / f"frame_{ts:g}.png"), cv2.resize(fr, (a.width, int(H * scale))))
        ov = fr.copy()
        for i, t in enumerate(tracks):
            m = t["masks"].get(k)
            if m is None:
                near = [j for j in t["masks"] if abs(j - k) <= 2]
                m = t["masks"][min(near, key=lambda j: abs(j - k))] if near else None
            if m is None:
                continue
            m = cv2.resize(np.asarray(m, np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
            c = (0, 0, 255) if t["prompt"] == a.focus else COLORS[i % len(COLORS)]
            ov[m] = (0.45 * ov[m] + 0.55 * np.array(c)).astype(np.uint8)
            cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(ov, cs, -1, c, 3)
        cv2.imwrite(str(out / f"sam_{ts:g}.png"), cv2.resize(ov, (a.width, int(H * scale))))
        gi = int(np.argmin(np.abs(np.asarray(P["frame_idx"]) - k)))
        z = np.asarray(P["points"][gi], np.float32)[..., 2]
        z = np.where(np.asarray(P["valid"][gi]), z, np.nan)
        lo, hi = np.nanpercentile(z, 2), np.nanpercentile(z, 98)
        d = np.nan_to_num((np.clip(z, lo, hi) - lo) / max(hi - lo, 1e-6), nan=1.0)
        dep = cv2.applyColorMap((255 * (1 - d)).astype(np.uint8), cv2.COLORMAP_PLASMA)
        cv2.imwrite(str(out / f"depth_{ts:g}.png"), cv2.resize(dep, (a.width, int(H * scale))))
        if gi < len(P["flows"]):
            cv2.imwrite(str(out / f"flow_{ts:g}.png"), cv2.resize(flow_rgb(P["flows"][gi]), (a.width, int(H * scale))))
        print(f"t={ts}: frame {k}, geometry frame {int(P['frame_idx'][gi])}")
    print("->", out)


if __name__ == "__main__":
    main()
