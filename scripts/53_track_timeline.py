"""Track timeline + frame strip for one or more videos (12/11): what SAM tracked, where masks break, what the
extra prompts added, and where the expert says the event is. CPU, seconds per video.

Top panel   one row per track: filled where the mask is present (caption-prompt tracks green, tool prompts grey,
            extra-prompt tracks blue), gaps blank; vertical lines at the expert times (red, with the expert object
            name) and at the verified existence events of the series when a work folder is given (black ticks).
Bottom      6 frames spread over the video with every mask outline (same colours) so the viewer sees what each
            track is.
  python scripts/53_track_timeline.py $S --raw raw_x --ids /tmp/probe5.csv --out work/results/timelines_x
  python scripts/53_track_timeline.py $S --raw raw   --ids /tmp/probe5.csv --out work/results/timelines
Reads train/val only (refuses test ids).
"""
from __future__ import annotations
import gzip
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from _common import parser, setup, videos, work_dir

TOOLS = {"hand", "sponge", "cloth", "rag", "towel", "knife", "faucet", "stream of liquid"}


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


def outline(ax, mask, shape, color):
    import cv2
    m = cv2.resize(mask.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cs:
        c = c.reshape(-1, 2)
        ax.plot(np.r_[c[:, 0], c[0, 0]], np.r_[c[:, 1], c[0, 1]], color=color, lw=1.0)


def colour(tr):
    if tr.get("extra"):
        return "tab:blue"
    if tr["prompt"] in TOOLS:
        return "0.6"
    return "tab:green"


def main():
    p = parser(__doc__)
    p.add_argument("--raw", default="raw")
    p.add_argument("--ids", required=True, help="CSV with video_id (or a text list)")
    p.add_argument("--series", default=None, help="work folder whose series/ marks verified events (e.g. work_v2geo)")
    p.add_argument("--out", default=None)
    p.add_argument("--n-frames", type=int, default=6)
    a, cfg = setup(p)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matter.eval import rave as RV
    V = videos(cfg).set_index("video_id")
    txt = Path(a.ids).read_text().splitlines()
    ids = [l.split(",")[0].strip() for l in txt if l.strip() and not l.lower().startswith("video_id")]
    ids = [v for v in ids if v in V.index and V.loc[v, "split"] != "test"]
    S = pd.read_pickle(Path(cfg["paths"]["work"]) / "statements_llm.pkl")
    gts = RV.gt_from_statements(S, ids)
    out = Path(a.out or work_dir(cfg, "results") / f"timelines_{a.raw}")
    out.mkdir(parents=True, exist_ok=True)
    raw_dir = work_dir(cfg, a.raw)
    for vid in ids:
        f = raw_dir / f"{vid}.pkl.gz"
        if not f.exists():
            print("no raw:", vid)
            continue
        with gzip.open(f, "rb") as g:
            P = pickle.load(g)
        r = V.loc[vid]
        fps, T = P["fps"], P["n_native"]
        tracks = sorted(P["tracks"], key=lambda t: (bool(t.get("extra")), t["prompt"] in TOOLS, t["prompt"], str(t["obj_id"])))
        ev_t = []
        if a.series:
            sf = Path(a.series) / "series" / f"{vid}.pkl"
            if sf.exists():
                from matter.pipeline import load
                d = load(sf)
                ev_t = [(o.obj, x.kind, x.t) for o in d["objs"] for x in o.disc if x.verified and x.kind in ("vanish", "appear")]
        n = len(tracks)
        fig = plt.figure(figsize=(14, 3.2 + 0.28 * n + 3.0))
        gs = fig.add_gridspec(2, 1, height_ratios=[0.5 + 0.28 * n, 3.0])
        ax = fig.add_subplot(gs[0])
        for i, tr in enumerate(tracks):
            pres = tr["area"] > 0
            t_ = np.arange(T) / fps
            ax.fill_between(t_, i - 0.4, i + 0.4, where=pres, color=colour(tr), step="mid", alpha=0.85, lw=0)
            lab = f"{tr['prompt']}#{tr['obj_id']}" + ("  [extra]" if tr.get("extra") else "")
            ax.text(-0.05, i, lab, ha="right", va="center", fontsize=7, transform=ax.get_yaxis_transform())
        for (a0, b0, pats, nouns) in gts.get(vid, []):
            ax.axvspan(a0 - 0.02, b0 + 0.02, color="red", alpha=0.25)
            ax.text((a0 + b0) / 2, n - 0.3, "/".join(sorted(nouns))[:30], color="red", fontsize=7, ha="center")
        for (obj, kind, t) in ev_t:
            ax.plot([t, t], [-0.5, n - 0.5], color="black", lw=0.8)
            ax.text(t, -0.6, f"{obj.split('#')[0]} {kind[0]}", fontsize=6, ha="center", va="top")
        ax.set_xlim(0, T / fps)
        ax.set_ylim(-0.8, n - 0.2)
        ax.set_yticks([])
        ax.set_xlabel("s")
        cap = str(r.get("caption", ""))[:110]
        ax.set_title(f"{vid}  [{r.subset}/{r.split}]  raw={a.raw}  tracks={n}   caption: {cap}", fontsize=9, loc="left")
        ax.set_xticks(np.arange(0, T / fps + 0.01, 0.5), minor=True)
        ax.grid(axis="x", which="both", alpha=0.2)
        # frames
        ts = np.linspace(0, T - 1, a.n_frames).round().astype(int)
        fr = frames_at(r.video_path, ts)
        H, W = P["frame_shape"]
        sub = gs[1].subgridspec(1, a.n_frames)
        for c, t in enumerate(ts):
            axf = fig.add_subplot(sub[c])
            axf.imshow(fr.get(int(t), np.zeros((H, W, 3), np.uint8)))
            for tr in tracks:
                m = tr["masks"].get(int(t))
                if m is not None:
                    outline(axf, m, (H, W), colour(tr))
            axf.set_title(f"{t / fps:.1f}s", fontsize=8)
            axf.axis("off")
        fig.tight_layout()
        png = out / f"{vid}.png"
        fig.savefig(png, dpi=110)
        plt.close(fig)
        extra = [t for t in tracks if t.get("extra")]
        print(f"{vid}: {n} tracks ({len(extra)} extra: {sorted({t['prompt'] for t in extra})}) -> {png}")


if __name__ == "__main__":
    main()
