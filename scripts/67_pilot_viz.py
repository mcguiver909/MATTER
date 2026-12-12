"""Pilot: physical-evidence card for one candidate (low-cost visualisations from the raw cache; no re-inference).

  python scripts/67_pilot_viz.py $S --video T1_00067 --prompt bowl --obj m2 --kind D --t 2.5 \
      [--checkpoint <work>/pilot/training_logs/supervised/fold_0/seed_0/best_checkpoint.joblib] [--gif]
  python scripts/67_pilot_viz.py $S --top 12 --model supervised [--table oracle]   # top/bottom OOF cases

With --top every case is explained by the checkpoint of ITS validation fold (the model that produced its OOF score and
never saw its scene; audit I-18); the printed logit must equal the OOF score.

Panels: (1) frames at t-1, t-0.5, t, t+0.5, t+1 s with SAM masks (target red, hands blue, others grey, last location
dashed); (2) MoGe relative depth at the nearest geometry frame with target/occluder outlines and median depths
(relative depth, not metric); (3) RAFT flow colour map at the step into t; (4) context vector by group (standardised by
the checkpoint's CN statistics); (5) decision evidence per feature: coef x z (logistic head) or gradient x input (MLP, first
order; integrated gradients are not implemented); (6) evidence record + reliability + GT
label. DINO similarity: N/A (embeddings not cached). Output: <work>/pilot[/<table>]/cards/<video>_<prompt>_<obj>_<kind>_<t>.png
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
from matter.context import candidates_and_context, FEATURES, GROUPS, ORACLE_GROUPS, HAND  # noqa: E402
from matter.pilot_viz import overlay, flow_rgb  # noqa: E402
from matter.pilot import PilotModel, evidence_record, evidence_reliability, contributions  # noqa: E402


def card(cfg, row, P, frames, model, out_dir, gif=False):
    row = row.copy()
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
    feats = model.features if model is not None else FEATURES
    one = pd.DataFrame([row])
    z_ = model._X(one)[0] if model is not None else np.nan_to_num(one[feats].to_numpy(float))[0]
    contrib, cname = contributions(model, one) if model is not None and (model.coef is not None or model.name == "mlp") else (None, "")
    GC = dict(spatial="#4c72b0", temporal="#55a868", relational="#c44e52", identity="#8172b2", visibility="#937860")
    group_of = {f: g for gm in (GROUPS, ORACLE_GROUPS) for g, fs in gm.items() for f in fs}
    ypos = np.arange(len(feats))
    ax.barh(ypos, z_, color=[GC.get(group_of.get(f), "#999") for f in feats])
    ax.set_yticks(ypos); ax.set_yticklabels(feats, fontsize=7); ax.invert_yaxis(); ax.set_xlabel("standardised value (z, training statistics of the checkpoint)" if model is not None else "raw value")
    ax.set_title("context vector C (blue spatial / green temporal / red relational / purple identity / brown visibility)", fontsize=10)
    ax = fig.add_subplot(gs[2, 3:5])
    if contrib is not None:
        contrib = contrib[0]
        logit = float(model.score(one)[0])
        if "score" in row.index:
            assert abs(logit - float(row["score"])) < 1e-4, f"card logit {logit} != OOF score {row['score']}"
        order = np.argsort(np.abs(contrib))[::-1][:15]
        ax.barh(np.arange(len(order)), contrib[order], color=np.where(contrib[order] > 0, "#c44e52", "#4c72b0"))
        ax.set_yticks(np.arange(len(order))); ax.set_yticklabels([feats[i] for i in order], fontsize=7); ax.invert_yaxis()
        ax.set_title(f"decision evidence: {cname} (logit {logit:+.2f}); red raises the violation score", fontsize=10)
    else:
        ax.text(0.05, 0.5, "no learned checkpoint -> no decision evidence"); ax.axis("off")
    rel = float(evidence_reliability(pd.DataFrame([row]))[0])
    fig.suptitle(f"{row.video_id} {row.prompt}#{row.obj_id} {row.kind} @ {row.t:.2f}s  label={row.get('label', '?')} cause={row.get('cause', '')}  "
                 f"reliability r={rel:.2f}  subset={row.get('subset', '?')}", fontsize=11)
    name = f"{row.video_id}_{row.prompt}_{row.obj_id}_{row.kind}_{row.t:.2f}"
    fig.tight_layout(); fig.savefig(out_dir / f"{name}.png", dpi=130); plt.close(fig)
    (out_dir / f"{name}.json").write_text(json.dumps(dict(row={k_: (float(v) if isinstance(v, (np.floating, float, int, np.integer)) else str(v)) for k_, v in row.items()},
                                                          evidence=rec, reliability=rel,
                                                          contribution=None if contrib is None else dict(zip(feats, map(float, contrib)))), indent=1))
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
    p.add_argument("--model", default="supervised"); p.add_argument("--table", default="candidates", help="candidates | oracle"); p.add_argument("--split", default="dev")
    a, cfg = setup(p)
    from matter.video import read_frames
    V = videos(cfg).set_index("video_id")
    orc = a.table.startswith("oracle")
    pd_ = work_dir(cfg, "pilot")
    root = work_dir(cfg, "pilot", a.table) if orc else pd_
    out_dir = root / "cards"; out_dir.mkdir(exist_ok=True)
    model, by_fold = PilotModel.load(a.checkpoint) if a.checkpoint else None, {}
    if a.top:
        df = pd.read_pickle(pd_ / f"{a.table}_{a.split}.pkl")
        oof = pd.read_pickle(root / "results" / "oof_scores.pkl")
        key = ["row_id"] if orc else ["video_id", "track", "kind", "t"]
        df = df.merge(oof["index"][key].assign(score=oof["oof"][a.model], fold=oof["fold"]), on=key)
        dino_f = pd_ / f"{a.table}_{a.split}_dino.pkl"
        if dino_f.exists():
            df = df.merge(pd.read_pickle(dino_f), on=key, how="left", suffixes=("", "_dino"))
        for ty in ("D", "A", "R"):
            df[f"is_{ty}"] = (df.kind == ty).astype(float)
        if orc:
            df = df[df.neg_type.isin(["", "cn_hard"])]
        viol = df[df.label == "violation"].sort_values("score")
        cn = df[(df.subset == "CN") & (df.label == "normal")].sort_values("score")
        sel = pd.concat([viol.tail(a.top // 3).assign(case="violation_high"), viol.head(a.top // 3).assign(case="violation_missed"),
                         cn.tail(a.top // 3).assign(case="cn_false_event")])
        if model is None:
            for k in sorted(sel.fold.unique()):
                by_fold[k] = PilotModel.load(root / "training_logs" / a.model / f"fold_{k}" / "seed_0" / "best_checkpoint.joblib")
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
            print("wrote", card(cfg, row, P, frames, model or by_fold.get(row.get("fold")), out_dir, a.gif))


if __name__ == "__main__":
    main()
