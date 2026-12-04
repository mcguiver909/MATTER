"""VideoMAE-B starting-point model M0 (MCG-NJU/videomae-base, Kinetics-400 self-supervised pre-training).

Fine-tuned on "conservation violation (P) vs rest" (E1–E3 share this model), then frozen; the 768-d
[CLS-mean] feature of every video is stored for the fusion head. Licence: CC BY-NC 4.0 (non-commercial).
"""
from __future__ import annotations
import numpy as np


def sample_clip(path: str, num_frames: int = 16, size: int = 224):
    """Uniformly sample num_frames RGB frames, resized to size×size."""
    import cv2
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idx = set(np.linspace(0, max(n - 1, 0), num_frames).round().astype(int).tolist())
    frames, i = [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i in idx:
            frames.append(cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), (size, size), interpolation=cv2.INTER_AREA))
        i += 1
    cap.release()
    while len(frames) < num_frames:
        frames.append(frames[-1] if frames else np.zeros((size, size, 3), np.uint8))
    return np.stack(frames[:num_frames])


class ClipDataset:
    def __init__(self, paths, labels, processor, num_frames=16, size=224):
        self.p, self.y, self.proc, self.nf, self.sz = list(paths), list(labels), processor, num_frames, size

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        import torch
        clip = sample_clip(self.p[i], self.nf, self.sz)
        x = self.proc(list(clip), return_tensors="pt")["pixel_values"][0]
        return x, torch.tensor(float(self.y[i]))


def layer_decay_groups(model, lr, decay, wd=0.05):
    n_layers = model.config.num_hidden_layers
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "encoder.layer." in name:
            lid = int(name.split("encoder.layer.")[1].split(".")[0]) + 1
        elif "embeddings" in name:
            lid = 0
        else:
            lid = n_layers + 1
        scale = decay ** (n_layers + 1 - lid)
        g = groups.setdefault(lid, dict(params=[], lr=lr * scale, weight_decay=wd))
        g["params"].append(p)
    return list(groups.values())


def finetune(train_paths, train_y, val_paths, val_y, cfg: dict, out_dir: str):
    import torch
    from torch.utils.data import DataLoader
    from transformers import VideoMAEForVideoClassification, VideoMAEImageProcessor
    from sklearn.metrics import roc_auc_score
    c = cfg["videomae"]
    dev = torch.device("cuda")
    proc = VideoMAEImageProcessor.from_pretrained(c["repo"])
    model = VideoMAEForVideoClassification.from_pretrained(c["repo"], num_labels=1).to(dev)
    tr = DataLoader(ClipDataset(train_paths, train_y, proc, c["num_frames"], c["size"]), batch_size=c["batch_size"],
                    shuffle=True, num_workers=4, drop_last=True)
    va = DataLoader(ClipDataset(val_paths, val_y, proc, c["num_frames"], c["size"]), batch_size=c["batch_size"],
                    num_workers=4)
    opt = torch.optim.AdamW(layer_decay_groups(model, c["lr"], c["layer_decay"]))
    steps = c["epochs"] * len(tr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in opt.param_groups], total_steps=steps,
                                                pct_start=0.1)
    scaler = torch.cuda.amp.GradScaler(enabled=c["fp16"])
    pos = float(np.mean(train_y))
    pw = torch.tensor((1 - pos) / max(pos, 1e-6), device=dev)
    best = -1
    for ep in range(c["epochs"]):
        model.train()
        for x, y in tr:
            x, y = x.to(dev), y.to(dev)
            with torch.autocast("cuda", enabled=c["fp16"]):
                logit = model(pixel_values=x).logits.squeeze(-1)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logit.float(), y, pos_weight=pw)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
        model.eval()
        ls, ys = [], []
        with torch.no_grad(), torch.autocast("cuda", enabled=c["fp16"]):
            for x, y in va:
                ls.append(model(pixel_values=x.to(dev)).logits.squeeze(-1).float().cpu().numpy())
                ys.append(y.numpy())
        auc = roc_auc_score(np.concatenate(ys), np.concatenate(ls))
        print(f"epoch {ep}: val AUROC {auc:.4f}", flush=True)
        if auc > best:
            best = auc
            model.save_pretrained(out_dir)
            proc.save_pretrained(out_dir)
    return best


def extract_features(paths, model_dir: str, cfg: dict, batch_size=16):
    """768-d mean-pooled last hidden state of the fine-tuned (frozen) encoder."""
    import torch
    from torch.utils.data import DataLoader
    from transformers import VideoMAEForVideoClassification, VideoMAEImageProcessor
    c = cfg["videomae"]
    dev = torch.device("cuda")
    proc = VideoMAEImageProcessor.from_pretrained(model_dir)
    model = VideoMAEForVideoClassification.from_pretrained(model_dir).to(dev).eval()
    dl = DataLoader(ClipDataset(paths, [0] * len(paths), proc, c["num_frames"], c["size"]), batch_size=batch_size,
                    num_workers=4)
    feats = []
    with torch.no_grad(), torch.autocast("cuda", enabled=c["fp16"]):
        for x, _ in dl:
            h = model.videomae(pixel_values=x.to(dev)).last_hidden_state.mean(1)
            feats.append(h.float().cpu().numpy())
    return np.concatenate(feats)
