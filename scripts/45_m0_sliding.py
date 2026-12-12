"""M0 sliding-window time baseline (prereg §19 B): the fine-tuned VideoMAE-B classifier of E3 (the M0 backbone; the
M0 fusion head is not stored) scores short windows of every Physion-Eval-RAVE video; 44_rave_eval.py turns the
window scores into one predicted time per video with the rule chosen on val.

  CUDA_VISIBLE_DEVICES=0 python scripts/45_m0_sliding.py $S --split val
  CUDA_VISIBLE_DEVICES=0 python scripts/45_m0_sliding.py $S --split test     # after the freeze and the val choice

Windows: lengths 1.0 s and 2.0 s (the val choice in 44 picks one, with the prediction rule), stride 0.25 s; in each
window the model's num_frames frames are taken uniformly, as in training. Writes results/m0_sw_<split>.csv
(video_id, length, t0, t1, logit). M0 was not trained for localisation: this is the simplest way to get a time from
a trained video classifier, and is reported as such."""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from _common import parser, setup, videos, wd, EVAL_SUBSETS
from matter.eval.rave import rave_mask, windows


def read_frames(path: str, size: int):
    import cv2
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), (size, size), interpolation=cv2.INTER_AREA))
    cap.release()
    return np.stack(frames) if frames else np.zeros((0, size, size, 3), np.uint8), float(fps)


def window_clip(frames: np.ndarray, fps: float, t0: float, t1: float, nf: int) -> np.ndarray:
    """nf frames uniformly inside [t0, t1) (indices clipped to the video), as sample_clip does for the whole video."""
    a = int(np.floor(t0 * fps))
    b = max(a, int(np.ceil(t1 * fps)) - 1)
    idx = np.clip(np.linspace(a, b, nf).round().astype(int), 0, len(frames) - 1)
    return frames[idx]


def main():
    p = parser(__doc__)
    p.add_argument("--split", default="val", choices=["val", "test", "dev"])
    p.add_argument("--lengths", default="1.0,2.0")
    p.add_argument("--stride", type=float, default=0.25)
    p.add_argument("--all", action="store_true", help="pilot v3.1: all P/HN/CN videos of the split (dev = train+val), "
                   "not only RAVE, so window logits exist for normal candidates (M2/M4)")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--limit", type=int, default=0, help="first N videos only (a quick check)")
    a, cfg = setup(p)
    R = wd(cfg, "results")
    if a.split == "test":
        if not any(R.glob("frozen_*")):
            raise SystemExit("test is read after the freeze only (prereg §19)")
        if not (R / "m0_sw_rule.json").exists():
            raise SystemExit("choose the window length and rule on val first (44_rave_eval.py --split val)")
        lengths = [float(json.load(open(R / "m0_sw_rule.json"))["length"])]
    else:
        lengths = [float(x) for x in a.lengths.split(",")]
    V = videos(cfg)
    if a.split == "dev":
        print("WARNING (audit I-02): the e3 VideoMAE checkpoint was fine-tuned on train and early-stopped on val, so "
              "dev window logits are IN-SAMPLE. 64 reports M2/M4 only with --allow-vm-leak and labels them as such.", flush=True)
    splits = ["train", "val"] if a.split == "dev" else [a.split]
    V = V[V.subset.isin(EVAL_SUBSETS) & V.split.isin(splits)].reset_index(drop=True)
    V = V[(rave_mask(V) if not a.all else np.ones(len(V), bool)) & (V.video_path.fillna("") != "")]
    if a.limit:
        V = V.head(a.limit)
    print(f"{a.split}: {len(V)} RAVE videos, window lengths {lengths} s, stride {a.stride} s", flush=True)

    import torch
    from transformers import VideoMAEForVideoClassification, VideoMAEImageProcessor
    c = cfg["videomae"]
    mdir = str(wd(cfg, "videomae", "e3"))
    proc = VideoMAEImageProcessor.from_pretrained(mdir)
    model = VideoMAEForVideoClassification.from_pretrained(mdir).to("cuda").eval()
    rows = []
    for i, r in enumerate(V.itertuples()):
        frames, fps = read_frames(r.video_path, c["size"])
        if len(frames) == 0 or fps <= 0:
            print(f"  skip {r.video_id}: unreadable", flush=True)
            continue
        dur = len(frames) / fps
        jobs = [(L, t0, t1) for L in lengths for t0, t1 in windows(dur, L, a.stride)]
        for k in range(0, len(jobs), a.batch):
            chunk = jobs[k:k + a.batch]
            x = torch.stack([proc(list(window_clip(frames, fps, t0, t1, c["num_frames"])),
                                  return_tensors="pt")["pixel_values"][0] for _, t0, t1 in chunk]).to("cuda")
            with torch.no_grad(), torch.autocast("cuda", enabled=c["fp16"]):
                lg = model(pixel_values=x).logits.squeeze(-1).float().cpu().numpy()
            rows += [dict(video_id=r.video_id, length=L, t0=t0, t1=t1, logit=float(v)) for (L, t0, t1), v in zip(chunk, lg)]
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(V)}", flush=True)
    out = R / f"m0_sw_{a.split}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"{len(rows)} windows -> {out}")


if __name__ == "__main__":
    main()
