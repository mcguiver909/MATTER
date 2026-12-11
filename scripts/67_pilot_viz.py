"""Pilot: physical-evidence card for one candidate (low-cost visualisations from the raw cache; no re-inference).

  python scripts/67_pilot_viz.py $S --video T1_00067 --prompt bowl --obj m2 --kind D --t 2.5 \
      [--checkpoint <work>/pilot/training_logs/supervised/fold_0/seed_0/best_checkpoint.joblib] [--gif]
  python scripts/67_pilot_viz.py $S --top 12 --model supervised      # cards for top/bottom/boundary OOF cases

Panels: (1) frames at t-1, t-0.5, t, t+0.5, t+1 s with SAM masks (target red, hands blue, others grey, last location
dashed); (2) MoGe relative depth at the nearest geometry frame with target/occluder outlines and median depths
(relative depth, not metric); (3) RAFT flow colour map at the step into t; (4) context vector by group (standardised by
the checkpoint's CN statistics); (5) logistic contribution coef x z per feature (decision evidence; only with a
logistic checkpoint) or MLP integrated-gradients (if the checkpoint is an MLP); (6) evidence record + reliability + GT
label. DINO similarity: N/A (embeddings not cached). Output: <work>/pilot/cards/<video>_<prompt>_<obj>_<kind>_<t>.png
+ .json (+ .mp4 with --gif). Perception panels are perception evidence; panel 5 is decision evidence - keep apart.
"""
from __future__ import annotations
import gzip
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from _common import parser, setup, videos  # noqa: E402
from matter.config import work_dir  # noqa: E402
from matter.context import candidates_and_context, FEATURES, GROUPS, HAND  # noqa: E402
from matter.pilot import PilotModel, evidence_record, evidence_reliability  # noqa: E402


def overlay(frame, masks, colors, alpha=0.45):
    import cv2
    out = frame.copy()
    H, W = frame.shape[:2]
    for m, col in zip(masks, colors):
        if m is None:
            continue
        mm = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
        out[mm] = (alpha * np.array(col) + (1 - alpha) * out[mm]).astype(np.uint8)
        cs, _ = cv2.findContours(mm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cs, -1, tuple(int(c) for c in col), 2)
    return out


def flow_rgb(fl):
    import cv2
    mag, ang = cv2.cartToPolar(fl[..., 0].astype(np.float32), fl[..., 1].astype(np.float32))
    hsv = np.zeros((*fl.shape[:2], 3), np.uint8)
    hsv[..., 0] = (ang * 180 / np.pi / 2).astype(np.uint8); hsv[..., 1] = 255
    hsv[..., 2] = np.clip(mag / (np.percentile(mag, 99) + 1e-6) * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def card(cfg, row, P, frames, model, out_dir, gif=False):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fps, T = P["fps"], P["n_native"]
    tracks = P["tracks"]
    k = int(row.track); tr = tracks[k]
    t = int(round(row.t * fps))
    times = [t - int(fps), t - int(fps / 2), t, t + int(fps / 2), t + int(fps)]
    times = [min(max(x, 0), T - 1) for x in times]
    last_vis = max([tt for tt in range(T) if tr["area"][tt] > 0 and tt < t] or [0])
    fig = plt.figure(figsize=(18, 14))
    gs = fig.add_gridspec(3, 5, height_ratios=[1.0, 1.0, 2.2])
    for i, tt in enumerate(times):
        ax = fig.add_subplot(gs[0, i])
        masks, cols = [tr["masks"].get(tt)], [(255, 40, 40)]
        for j, o in enumerate(tracks):
            if j == k:
                continue
            masks.append(o["masks"].get(tt)); cols.append((40, 90, 255) if o["prompt"] in HAND else (170, 170, 170))
        img = overlay(frames[tt], masks, cols)
        if tr["masks"].get(tt) is None and tr["masks"].get(last_vis) is not None:
            img = overlay(img, [tr["masks"][last_vis]], [(255, 200, 0)], alpha=0.15)
        ax.imshow(img); ax.set_title(f"{tt / fps:.2f}s" + (" (event)" if tt == t else "")); ax.axis("off")
    # depth
    S_idx = np.asarray(P["frame_idx"]); gi = int(np.argmin(np.abs(S_idx - max(last_vis, 0))))
    ax = fig.add_subplot(gs[1, 0:2])
    z = np.asarray(P["points"][gi], np.float32)[..., 2]; z[~P["valid"][gi]] = np.nan
    ax.imshow(z, cmap="viridis"); ax.set_title(f"MoGe relative depth @ {S_idx[gi] / fps:.2f}s (valid only; not metric)"); ax.axis("off")
    # flow
    ax = fig.add_subplot(gs[1, 2:4])
    fi = min(max(int(np.searchsorted(S_idx, t, side="right") - 1), 0), len(P["flows"]) - 1) if P.get("flows") else None
    if fi is not None:
        ax.imshow(flow_rgb(np.asarray(P["flows"][fi], np.float32))); ax.set_title(f"RAFT flow step {S_idx[fi] / fps:.2f}->{S_idx[min(fi + 1, len(S_idx) - 1)] / fps:.2f}s")
    else:
        ax.text(0.1, 0.5, "no flow in raw"); ax.set_title("RAFT flow")
    ax.axis("off")
    ax = fig.add_subplot(gs[1, 4]); ax.axis("off")
    rec = evidence_record(row)
    dino_txt = "DINO: " + json.dumps({k: round(float(row[k]), 3) for k in row.index if str(k).startswith("dino_")}) if any(str(k).startswith("dino_") for k in row.index) else "DINO similarity: N/A (run 69)"
    ax.text(0, 1, dino_txt + "\n\nevidence record:\n" + json.dumps(rec, indent=1)[:900], va="top", fontsize=7, family="monospace")
    # context vector heatmap by group
    ax = fig.add_subplot(gs[2, 0:3])
    vals = np.array([row[f] for f in FEATURES], float)
    z_ = (np.nan_to_num(vals) - model.mean) / model.sd if model is not None and model.features == FEATURES else np.nan_to_num(vals)
    contrib = (z_ * model.coef) if model is not None and model.coef is not None and model.features == FEATURES else None
    ypos = np.arange(len(FEATURES))
    ax.barh(ypos, z_, color=[{"spatial": "#4c72b0", "temporal": "#55a868", "relational": "#c44e52", "identity": "#8172b2"}[next(g for g, fs in GROUPS.items() if f in fs)] for f in FEATURES])
    ax.set_yticks(ypos); ax.set_yticklabels(FEATURES, fontsize=7); ax.invert_yaxis(); ax.set_xlabel("standardised value (z, CN-train stats)" if model is not None else "raw value")
    ax.set_title("context vector C (blue spatial / green temporal / red relational / purple identity)")
    ax = fig.add_subplot(gs[2, 3:5])
    if contrib is not None:
        order = np.argsort(np.abs(contrib))[::-1][:15]
        ax.barh(np.arange(len(order)), contrib[order], color=np.where(contrib[order] > 0, "#c44e52", "#4c72b0"))
        ax.set_yticks(np.arange(len(order))); ax.set_yticklabels([FEATURES[i] for i in order], fontsize=7); ax.invert_yaxis()
        ax.set_title(f"decision evidence: coef x z (logit {float(z_ @ model.coef + model.intercept):+.2f}); red raises violation score")
    else:
        ax.text(0.05, 0.5, "no logistic checkpoint -> no decision evidence"); ax.axis("off")
    rel = float(evidence_reliability(pd.DataFrame([row]))[0])
    fig.suptitle(f"{row.video_id} {row.prompt}#{row.obj_id} {row.kind} @ {row.t:.2f}s  label={row.get('label', '?')} cause={row.get('cause', '')}  "
                 f"reliability r={rel:.2f}  subset={row.get('subset', '?')}", fontsize=11)
    name = f"{row.video_id}_{row.prompt}_{row.obj_id}_{row.kind}_{row.t:.2f}"
    fig.tight_layout(); fig.savefig(out_dir / f"{name}.png", dpi=130); plt.close(fig)
    (out_dir / f"{name}.json").write_text(json.dumps(dict(row={k_: (float(v) if isinstance(v, (np.floating, float, int, np.integer)) else str(v)) for k_, v in row.items()},
                                                          evidence=rec, reliability=rel,
                                                          contribution=None if contrib is None else dict(zip(FEATURES, map(float, contrib)))), indent=1))
    if gif:
        import cv2
        w = cv2.VideoWriter(str(out_dir / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 4, (frames.shape[2], frames.shape[1]))
        for tt in range(max(0, t - int(fps)), min(T, t + int(fps) + 1)):
            img = overlay(frames[tt], [tr["masks"].get(tt)] + [o["masks"].get(tt) for j, o in enumerate(tracks) if j != k],
                          [(255, 40, 40)] + [((40, 90, 255) if o["prompt"] in HAND else (170, 170, 170)) for j, o in enumerate(tracks) if j != k])
            cv2.putText(img, f"{tt / fps:.2f}s", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            w.write(img[..., ::-1])
        w.release()
    return out_dir / f"{name}.png"


def main():
    p = parser("pilot viz")
    p.add_argument("--video"); p.add_argument("--prompt"); p.add_argument("--obj"); p.add_argument("--kind"); p.add_argument("--t", type=float)
    p.add_argument("--checkpoint", default=None); p.add_argument("--raw", default="raw"); p.add_argument("--gif", action="store_true")
    p.add_argument("--top", type=int, default=0, help="select cases from OOF scores: top-k violations, top-k CN false events, k boundary")
    p.add_argument("--model", default="supervised"); p.add_argument("--split", default="dev")
    a, cfg = setup(p)
    from matter.video import read_frames
    V = videos(cfg).set_index("video_id")
    out_dir = work_dir(cfg, "pilot", "cards")
    pd_ = work_dir(cfg, "pilot")
    model = PilotModel.load(a.checkpoint) if a.checkpoint else None
    if a.top:
        df = pd.read_pickle(pd_ / f"candidates_{a.split}.pkl")
        oof = pd.read_pickle(pd_ / "results" / "oof_scores.pkl")
        df = df.merge(oof["index"].assign(score=oof["oof"][a.model]), on=["video_id", "track", "kind", "t"])
        dino_f = pd_ / f"candidates_{a.split}_dino.pkl"
        if dino_f.exists():
            df = df.merge(pd.read_pickle(dino_f), on=["video_id", "track", "kind", "t"], how="left")
        viol = df[df.label == "violation"].sort_values("score")
        cn = df[(df.subset == "CN") & (df.label == "normal")].sort_values("score")
        sel = pd.concat([viol.tail(a.top // 3).assign(case="violation_high"), viol.head(a.top // 3).assign(case="violation_missed"),
                         cn.tail(a.top // 3).assign(case="cn_false_event")])
        if model is None:
            ck = pd_ / "training_logs" / a.model / "fold_0" / "seed_0" / "best_checkpoint.joblib"
            model = PilotModel.load(ck) if ck.exists() else None
        sel.to_csv(out_dir / f"selection_{a.model}.csv", index=False)
        print("selection rule: top/bottom OOF violations and highest-scoring CN normals (not hand-picked)")
    else:
        assert a.video and a.prompt and a.obj and a.kind and a.t is not None
        sel = pd.DataFrame([dict(video_id=a.video, prompt=a.prompt, obj_id=a.obj, kind=a.kind, t=a.t)])
    for vid, g in sel.groupby("video_id"):
        with gzip.open(work_dir(cfg, a.raw) / f"{vid}.pkl.gz", "rb") as f:
            P = pickle.load(f)
        if not a.top:     # recompute the candidate row for the requested track/time
            C = pd.DataFrame(candidates_and_context(P, cfg))
            C["video_id"] = vid
            m = (C.prompt == a.prompt) & (C.obj_id == a.obj) & (C.kind == a.kind) & ((C.t - a.t).abs() < 0.2)
            if not m.any():
                print("no candidate at that time; nearest:", C[(C.prompt == a.prompt) & (C.obj_id == a.obj)][["kind", "t"]].to_string()); continue
            g = C[m]
        frames, _, _, _ = read_frames(V.loc[vid, "video_path"])
        for _, row in g.iterrows():
            print("wrote", card(cfg, row, P, frames, model, out_dir, a.gif))


if __name__ == "__main__":
    main()
