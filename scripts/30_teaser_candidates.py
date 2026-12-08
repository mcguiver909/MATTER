"""Teaser candidates (Fig. 1, 12/08 pre-registration §10.2): picked only AFTER the test evaluation, from saved
outputs; expert time stamps are used here for selection and display, never for measurement or thresholds.

  violation  test V1 events of R-full matched to an expert time (11_evaluate.py e5_pairs), smallest |Δt| first;
             each with 4 frames around the event and the object's quantity q(t) or presence E(t), MATTER's time
             and the expert's time on one axis
  withheld   liquid-level series in a pour context whose level is measured early but becomes unmeasurable because
             the surface is occluded (per-frame reasons from the measurement trace), so the level verdict is Unknown

  python scripts/30_teaser_candidates.py $S --fusion-tag cf --top 8
Outputs  work/results/teaser/{candidates.csv, v_<video>_<obj>.png, u_<video>_<obj>.png}
"""
from __future__ import annotations
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from _common import parser, setup, videos, wd, load_all_series
from matter.video import read_frames

POUR = re.compile(r"\b(pour|pours|poured|pouring|fill|fills|filled|filling)\b", re.I)


def strip(ax_row, path, times, max_side=320):
    fr, ts, _, _ = read_frames(path, fps=None, max_side=max_side)
    for ax, t in zip(ax_row, times):
        ax.axis("off")
        if len(fr):
            k = int(np.argmin(abs(ts - t)))
            ax.imshow(fr[k]); ax.set_title(f"{ts[k]:.1f}s", fontsize=6)


def plot_case(out, path, o, t_mark: dict, title: str, quantity=True):
    fig = plt.figure(figsize=(6.4, 2.4))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.3, 1])
    t0 = min(t_mark.values())
    times = [max(0, t0 - 1.0), max(0, t0 - 0.3), t0 + 0.3, t0 + 1.0]
    strip([fig.add_subplot(gs[0, j]) for j in range(4)], path, times)
    ax = fig.add_subplot(gs[1, :])
    if quantity and np.isfinite(o.q).any():
        ax.plot(o.t, o.q, ".-", ms=3, lw=0.8, color="#1f6fb2"); ax.set_ylabel("q(t)", fontsize=7)
    else:
        ax.step(o.t, o.present.astype(float), where="post", color="#1f6fb2"); ax.set_ylabel("E(t)", fontsize=7)
    for (lab, t), c in zip(t_mark.items(), ("#d95f02", "0.2", "#7570b3")):
        ax.axvline(t, color=c, ls="--", lw=0.9, label=lab)
    ax.legend(fontsize=6, frameon=False, loc="upper right"); ax.tick_params(labelsize=6)
    ax.set_xlabel("time (s)", fontsize=7)
    fig.suptitle(title, fontsize=7)
    fig.tight_layout(pad=0.3)
    fig.savefig(out, dpi=200); plt.close(fig)


def violation_candidates(cfg, V, FT, top):
    R = wd(cfg, "results")
    f = R / f"e5_pairs{FT}.csv"
    if not f.exists():
        print("no e5 pairs (run 11_evaluate.py with --gt-events first)"); return []
    P = pd.read_csv(f)
    P = P[P.pattern_pred == "V1"].assign(adt=lambda d: (d.t_pred - d.t_gt).abs()).sort_values("adt").head(top)
    data = load_all_series(cfg, P.video_id.unique())
    rows = []
    for r in P.itertuples():
        objs = data.get(r.video_id, {}).get("objs", [])
        o = next((x for x in objs if x.obj.split("#")[0] == r.obj_pred), objs[0] if objs else None)
        if o is None:
            continue
        path = V.loc[r.video_id, "video_path"]
        png = wd(cfg, "results", "teaser") / f"v_{r.video_id[:12]}_{o.obj.replace('#', '_')}.png"
        plot_case(png, path, o, {"MATTER": r.t_pred, "expert": r.t_gt},
                  f"V1 {o.obj} ({o.material}) | {V.loc[r.video_id, 'model']} | |Δt| {r.adt:.2f}s",
                  quantity=o.proxy != "exist")
        rows.append(dict(kind="violation", video_id=r.video_id, obj=o.obj, t=r.t_pred, t_expert=r.t_gt,
                         abs_dt=r.adt, png=png.name))
    return rows


def withheld_candidates(cfg, V, split, top):
    ids = V[(V.split == split) & V.caption.fillna("").str.contains(POUR)].index
    data = load_all_series(cfg, ids)
    rows = []
    for v, d in data.items():
        tr = d.get("stats", {}).get("trace", {}).get("level", [])
        occ = [(ob, fi) for ob, fi, why in tr if str(why).startswith("occluded")]
        for o in d["objs"]:
            if o.proxy != "level" or not occ:
                continue
            fin = np.isfinite(o.q)
            if fin.sum() < 3 or fin[-max(3, len(fin) // 5):].any():
                continue                              # measured early, never measured near the end
            frames = sorted(fi for ob, fi in occ if ob == o.obj)
            if not frames:
                continue
            t_last = float(o.t[np.where(fin)[0][-1]])
            rows.append(dict(kind="withheld", video_id=v, obj=o.obj, t=t_last, n_occluded_frames=len(frames),
                             reason="surface occluded"))
    rows = sorted(rows, key=lambda r: -r["n_occluded_frames"])[:top]
    for r in rows:
        o = next(x for x in data[r["video_id"]]["objs"] if x.obj == r["obj"])
        png = wd(cfg, "results", "teaser") / f"u_{r['video_id'][:12]}_{o.obj.replace('#', '_')}.png"
        plot_case(png, V.loc[r["video_id"], "video_path"], o, {"last level": r["t"]},
                  f"level Unknown: surface occluded | {o.obj} | {V.loc[r['video_id'], 'model']}")
        r["png"] = png.name
    return rows


def main():
    ap = parser(__doc__)
    ap.add_argument("--fusion-tag", default="cf")
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--withheld-split", default="val", help="where to look for withheld cases (val keeps test unread)")
    a, cfg = setup(ap)
    FT = f"_{a.fusion_tag}" if a.fusion_tag else ""
    V = videos(cfg).set_index("video_id")
    wd(cfg, "results", "teaser").mkdir(parents=True, exist_ok=True)
    rows = violation_candidates(cfg, V, FT, a.top) + withheld_candidates(cfg, V, a.withheld_split, a.top)
    out = wd(cfg, "results", "teaser") / "candidates.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"{len(rows)} candidates -> {out}")


if __name__ == "__main__":
    main()
