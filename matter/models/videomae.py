"""VideoMAE-B starting-point model M0 (MCG-NJU/videomae-base, Kinetics-400 self-supervised pre-training).

Fine-tuned once per label definition (plan §4.4): "conservation violation (P) vs rest" for E1–E3 and
"violation vs normal" for E4; then frozen, and the 768-d mean-pooled feature of every video is stored for the
fusion head. Settings: 16 frames 224², AdamW lr 1e-4, layer decay 0.75, weight decay 0.05, batch 8 × grad
accumulation 4, 15 epochs with 2 warm-up epochs, drop path 0.1, fp16. Licence: CC BY-NC 4.0 (non-commercial).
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


def add_drop_path(model, rate: float):
    """Stochastic depth on both residual branches of every encoder layer (HF VideoMAE has none built in).
    Rates rise linearly from 0 to `rate` over the layers, as in the original VideoMAE recipe."""
    import types
    import torch
    layers = model.videomae.encoder.layer
    n = len(layers)

    def drop(x, p, training):
        if not training or p <= 0:
            return x
        keep = torch.rand((x.shape[0],) + (1,) * (x.dim() - 1), device=x.device, dtype=x.dtype) >= p
        return x * keep / (1 - p)

    for i, layer in enumerate(layers):
        p = rate * i / max(n - 1, 1)

        def forward(self, hidden_states, *args, _p=p, **kwargs):
            a = self.attention(self.layernorm_before(hidden_states), *args, **kwargs)
            a = a[0] if isinstance(a, tuple) else a
            hidden_states = hidden_states + drop(a, _p, self.training)
            x = self.intermediate(self.layernorm_after(hidden_states))
            x = self.output.dropout(self.output.dense(x))
            return hidden_states + drop(x, _p, self.training)

        layer.forward = types.MethodType(forward, layer)
    return model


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
    model = add_drop_path(VideoMAEForVideoClassification.from_pretrained(c["repo"], num_labels=1),
                          c.get("drop_path", 0.1)).to(dev)
    tr = DataLoader(ClipDataset(train_paths, train_y, proc, c["num_frames"], c["size"]), batch_size=c["batch_size"],
                    shuffle=True, num_workers=4, drop_last=True)
    va = DataLoader(ClipDataset(val_paths, val_y, proc, c["num_frames"], c["size"]), batch_size=c["batch_size"],
                    num_workers=4)
    opt = torch.optim.AdamW(layer_decay_groups(model, c["lr"], c["layer_decay"], c.get("weight_decay", 0.05)))
    accum = int(c.get("grad_accum", 4))
    steps = max(1, c["epochs"] * len(tr) // accum)
    warm = max(1, c.get("warmup_epochs", 2) * len(tr) // accum)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda k: (k + 1) / warm if k < warm else 0.5 * (1 + np.cos(np.pi * (k - warm) / max(steps - warm, 1))))
    scaler = torch.cuda.amp.GradScaler(enabled=c["fp16"])
    pos = float(np.mean(train_y))
    pw = torch.tensor((1 - pos) / max(pos, 1e-6), device=dev)
    best = -1
    import os
    os.makedirs(os.path.dirname(os.path.abspath(out_dir)) or ".", exist_ok=True)
    curve_f = open(f"{out_dir}_curve.csv", "w")                  # per-epoch train/val loss (12/11)
    curve_f.write("epoch,train_loss,val_loss,val_auroc\n")
    for ep in range(c["epochs"]):
        model.train()
        opt.zero_grad()
        tl = []
        for it, (x, y) in enumerate(tr):
            x, y = x.to(dev), y.to(dev)
            with torch.autocast("cuda", enabled=c["fp16"]):
                logit = model(pixel_values=x).logits.squeeze(-1)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logit.float(), y, pos_weight=pw) / accum
            tl.append(float(loss) * accum)
            scaler.scale(loss).backward()
            if (it + 1) % accum == 0 or it + 1 == len(tr):
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
                sched.step()
        model.eval()
        ls, ys = [], []
        with torch.no_grad(), torch.autocast("cuda", enabled=c["fp16"]):
            for x, y in va:
                ls.append(model(pixel_values=x.to(dev)).logits.squeeze(-1).float().cpu().numpy())
                ys.append(y.numpy())
        auc = roc_auc_score(np.concatenate(ys), np.concatenate(ls))
        vl = float(torch.nn.functional.binary_cross_entropy_with_logits(
            torch.tensor(np.concatenate(ls)), torch.tensor(np.concatenate(ys), dtype=torch.float32), pos_weight=pw.cpu()))
        print(f"epoch {ep}: train loss {np.mean(tl):.4f}  val loss {vl:.4f}  val AUROC {auc:.4f}", flush=True)
        curve_f.write(f"{ep},{np.mean(tl):.5f},{vl:.5f},{auc:.5f}\n")
        curve_f.flush()
        if auc > best:
            best = auc
            model.save_pretrained(out_dir)
            proc.save_pretrained(out_dir)
    curve_f.close()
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
