"""GPU diagnostic (12/11, RCA §6): what does the fine-tuned VideoMAE-B classifier (the baseline's backbone) use?

Loads the saved E3 checkpoint (work/videomae/e3, the full model: trained on all train scenes, best epoch by val
AUROC) and scores train and val videos with its own classification head under input variants:
  normal       16 uniformly sampled frames (as in training)
  single       the middle sampled frame repeated 16 times (no motion at all)
  shuffle      the 16 sampled frames in a random order (seeded; appearance kept, temporal order destroyed)
  reverse      the 16 frames backwards
  multiclip    3 clips of 16 frames, each from one third of the video; max logit (denser sampling)
Per variant and split: AUROC (E1/E2/E3), BCE loss with the training pos_weight, mean logit of P and non-P.
normal on train vs val gives the classifier's own over-fit. If single ≈ normal, the classifier decides from
appearance (generator look, scene type), not from change over time. Test videos are never read.

  CUDA_VISIBLE_DEVICES=1 python scripts/49_videomae_diag.py $S --variants normal,single,shuffle
  (≈ 1 pass of feature extraction per variant and split; multiclip costs 3 passes)
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from _common import parser, setup, wd, vmae_labeled


def frames_for(path, variant, nf, size, rng):
    import cv2
    from matter.models.videomae import sample_clip
    if variant in ("normal", "single", "shuffle", "reverse"):
        x = sample_clip(path, nf, size)
        if variant == "single":
            x = np.repeat(x[nf // 2][None], nf, 0)
        elif variant == "shuffle":
            x = x[rng.permutation(nf)]
        elif variant == "reverse":
            x = x[::-1]
        return [x]
    cap = cv2.VideoCapture(path)                                     # multiclip: three thirds of the video
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    want = [np.linspace(k * n / 3, (k + 1) * n / 3 - 1, nf).round().astype(int) for k in range(3)]
    need = set(np.concatenate(want).tolist())
    got, i = {}, 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i in need:
            got[i] = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), (size, size), interpolation=cv2.INTER_AREA)
        i += 1
    cap.release()
    last = got[max(got)] if got else np.zeros((size, size, 3), np.uint8)
    return [np.stack([got.get(j, last) for j in w]) for w in want]


def main():
    p = parser(__doc__)
    p.add_argument("--variants", default="normal,single,shuffle,reverse,multiclip")
    p.add_argument("--splits", default="train,val")
    p.add_argument("--max-videos", type=int, default=0, help="cap per split (0 = all), sampled by scene, seed 0")
    p.add_argument("--batch", type=int, default=16)
    a, cfg = setup(p)
    import torch
    from sklearn.metrics import roc_auc_score
    from transformers import VideoMAEForVideoClassification, VideoMAEImageProcessor
    c = cfg["videomae"]
    mdir = str(wd(cfg, "videomae", "e3"))
    proc = VideoMAEImageProcessor.from_pretrained(mdir)
    model = VideoMAEForVideoClassification.from_pretrained(mdir).cuda().eval()
    lab = vmae_labeled(cfg, "e3")
    lab = lab[lab.split.isin(a.splits.split(","))]                      # never test
    assert not (lab.split == "test").any()
    if a.max_videos:
        rng = np.random.default_rng(0)
        keep = []
        for sp, d in lab.groupby("split"):
            sc = d.scene.unique()
            rng.shuffle(sc)
            ids, n = [], 0
            for s in sc:
                if n >= a.max_videos:
                    break
                ids += list(d[d.scene == s].video_id)
                n = len(ids)
            keep += ids
        lab = lab[lab.video_id.isin(keep)]
    trn = lab[lab.split == "train"]
    pos = float(trn.y.mean()) if len(trn) else 0.3
    pw = torch.tensor((1 - pos) / max(pos, 1e-6))
    out = wd(cfg, "results") / "rca_1211"
    out.mkdir(parents=True, exist_ok=True)
    rows, scores = [], []
    for var in a.variants.split(","):
        rng = np.random.default_rng(0)
        logits = []
        paths = lab.video_path.tolist()
        for i in range(0, len(paths), a.batch):
            clips = [frames_for(pth, var, c["num_frames"], c["size"], rng) for pth in paths[i:i + a.batch]]
            k = len(clips[0])
            flat = [cl for cs in clips for cl in cs]
            x = torch.stack([proc(list(cl), return_tensors="pt")["pixel_values"][0] for cl in flat]).cuda()
            with torch.no_grad(), torch.autocast("cuda", enabled=c["fp16"]):
                lg = model(pixel_values=x).logits.squeeze(-1).float().cpu().numpy()
            logits += list(lg.reshape(-1, k).max(1))
            print(f"{var}: {min(i + a.batch, len(paths))}/{len(paths)}", end="\r", flush=True)
        L = lab.assign(logit=np.array(logits), variant=var)
        scores.append(L[["video_id", "split", "subset", "y", "variant", "logit"]])
        for sp, d in L.groupby("split"):
            lt, yt = torch.tensor(d.logit.to_numpy()), torch.tensor(d.y.to_numpy(float))
            r = dict(variant=var, split=sp, n=len(d),
                     bce_posweight=float(torch.nn.functional.binary_cross_entropy_with_logits(lt, yt, pos_weight=pw)),
                     mean_logit_P=d.logit[d.y == 1].mean(), mean_logit_N=d.logit[d.y == 0].mean())
            for name, negs in (("E1", ["CN"]), ("E2", ["HN"]), ("E3", ["HN", "CN"])):
                dd = d[d.subset.isin(["P"] + negs)]
                r[f"auroc_{name}"] = roc_auc_score(dd.y, dd.logit) if dd.y.nunique() == 2 else np.nan
            rows.append(r)
            print(f"\n{var:9s} {sp:5s} E3 AUROC {r['auroc_E3']:.3f}  BCE {r['bce_posweight']:.3f}", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(out / "videomae_diag.csv", index=False)
    pd.concat(scores).to_csv(out / "videomae_diag_scores.csv", index=False)
    print(R.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
