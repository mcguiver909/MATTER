"""Pilot cards: one page per pilot video with q(t), interaction intervals, events, evidence and a first-guess
cause for every event (for the human check, plan §5.6 step 1)."""
import json
import pickle
import numpy as np
from _common import parser, setup, videos, load_all_series, work_dir, ROOT
from matter.engine.core import detect, checkable
from matter.diagnostics import event_evidence, auto_attribution

p = parser(__doc__)
p.add_argument("--list", default=str(ROOT / "configs/pilot16.txt"))
a, cfg = setup(p)
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

V = videos(cfg).set_index("filename")
stems = [l.strip().replace(".mp4", "") for l in open(a.list) if l.strip()]
ids = [V.loc[s, "video_id"] for s in stems if s in V.index]
data = load_all_series(cfg, ids)
thf = work_dir(cfg, "calib") / "thresholds_mat.pkl"
th = pickle.load(open(thf, "rb")) if thf.exists() else None
out_dir = work_dir(cfg, "pilot_cards")
tau_c = 0.5
for stem in stems:
    if stem not in V.index or V.loc[stem, "video_id"] not in data:
        continue
    row, d = V.loc[stem], data[V.loc[stem, "video_id"]]
    card = dict(video=stem, subset=row["subset"], caption=row.get("caption"), stats=d["stats"],
                relations=d["relations"], timing=d["timing"], objects=[], events=[])
    fig, axes = plt.subplots(len(d["objs"]) or 1, 1, figsize=(7.2, 1.6 * max(len(d["objs"]), 1)), squeeze=False)
    for ax, s in zip(axes[:, 0], d["objs"]):
        src = s.area if s.proxy in ("exist", "area") else s.q
        ax.plot(s.t, src, lw=1.2, color="#333")
        ax.set_ylabel(f"{s.obj}\n({s.material})", fontsize=7)
        for r in s.rels:
            ax.axvspan(r.t_s, r.t_e, color={"pour": "#9ecae1", "wipe": "#c7e9c0", "cut": "#fdd0a2"}[r.kind], alpha=.5, lw=0)
        card["objects"].append(dict(obj=s.obj, material=s.material, valid_frac=float(s.Uq.mean()) if len(s.t) else 0))
        if th is None:
            continue
        ev, _ = detect(s, th, cfg)
        card["objects"][-1]["checkable"] = sorted(checkable(s, th, cfg))
        for e in ev:
            evd = event_evidence(e, s, d["stats"])
            evd["first_guess_cause"] = auto_attribution(evd)
            evd["trusted"] = bool(e.C >= tau_c)
            card["events"].append(evd)
            ax.axvline(e.t, color="#c00" if e.C >= tau_c else "#aaa", lw=1)
            ax.text(e.t, ax.get_ylim()[1], e.pattern, fontsize=6, va="top", color="#c00" if e.C >= tau_c else "#888")
    axes[-1, 0].set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(out_dir / f"{stem}.png", dpi=150)
    plt.close(fig)
    json.dump(card, open(out_dir / f"{stem}.json", "w"), indent=2, ensure_ascii=False, default=float)
print(f"cards in {out_dir}")
