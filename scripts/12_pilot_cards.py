"""Pilot result cards (plan §5.5 시험 실행): one page per video with frames + SAM masks, depth, q(t) with
interaction intervals and events, material, indicator, observed vs expected change and the verdict; plus
pilot_results.csv with one pass/fail column per module for the human check (분할 / 추적·ID / 깊이·크기 /
상호작용 / 판정), so failures can be attributed (plan §5.5 '실패를 모듈별로 나눈다')."""
import json
import pickle
import numpy as np
import pandas as pd
from _common import parser, setup, videos, load_all_series, wd, work_dir, ROOT
from matter.pipeline import load as load_raw
from matter.engine.rules import run_objects
from matter.engine.core import video_score, resolve
from matter.diagnostics import event_evidence, auto_attribution

p = parser(__doc__)
p.add_argument("--list", default=str(ROOT / "configs/pilot16.txt"))
p.add_argument("--series", default="series", help="measurement folder under work/ (e.g. series_pilot_v2)")
p.add_argument("--raw", default="raw", help="raw perception folder under work/ (e.g. raw_pilot_v1)")
p.add_argument("--out", default="pilot_cards", help="output folder under work/")
a, cfg = setup(p)
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

V = videos(cfg).set_index("filename")
stems = [l.strip().replace(".mp4", "") for l in open(a.list) if l.strip()]
ids = {s: V.loc[s, "video_id"] for s in stems if s in V.index}
data = load_all_series(cfg, ids.values(), folder=a.series)
thf = wd(cfg, "calib") / "thresholds_mat.pkl"
th = pickle.load(open(thf, "rb")) if thf.exists() else None
out_dir = wd(cfg, a.out)
rows = []
for stem, vid in ids.items():
    if vid not in data:
        continue
    row, d = V.loc[stem], data[vid]
    card = dict(video=stem, subset=row["subset"], caption=row.get("caption"), stats=d["stats"],
                relations=d["relations"], timing=d["timing"], objects=[], events=[])
    raw_f = next((f for f in (work_dir(cfg, a.raw) / f"{vid}.pkl", work_dir(cfg, a.raw) / f"{vid}.pkl.gz")
                  if f.exists()), None)
    P = load_raw(raw_f) if raw_f is not None else None
    n_obj = max(len(d["objs"]), 1)
    fig = plt.figure(figsize=(7.2, 2.2 + 1.4 * n_obj))
    gs = fig.add_gridspec(1 + n_obj, 4, height_ratios=[1.6] + [1] * n_obj)
    if P is not None:                          # frames with mask contours, and one depth map
        import cv2
        cap = cv2.VideoCapture(row["video_path"])
        T = P["n_native"]
        for j, t in enumerate(np.linspace(0, T - 1, 3).astype(int)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(t))
            ok, fr = cap.read()
            ax = fig.add_subplot(gs[0, j])
            ax.axis("off")
            if not ok:
                continue
            fr = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            for tr in P["tracks"]:
                m = tr["masks"].get(int(t))
                if m is not None:
                    m = cv2.resize(m.astype(np.uint8), (fr.shape[1], fr.shape[0]), interpolation=cv2.INTER_NEAREST)
                    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(fr, cs, -1, (255, 64, 64), 3)
            ax.imshow(fr)
            ax.set_title(f"t = {t / P['fps']:.1f} s", fontsize=7)
        ax = fig.add_subplot(gs[0, 3])
        ax.imshow(P["points"][len(P["points"]) // 2][..., 2].astype(float), cmap="viridis")
        ax.axis("off")
        ax.set_title("MoGe depth", fontsize=7)
    evs, conf, chk = [], [], set()
    if th is not None:
        evs, conf, chk, _, _ = run_objects(d["objs"], th, cfg, "R-full")
    tau_c = 0.5
    for i, s in enumerate(d["objs"]):
        ax = fig.add_subplot(gs[1 + i, :])
        src = s.area if s.proxy == "exist" else s.q
        ax.plot(s.t, src, lw=1.2, color="#333")
        ax.set_ylabel(f"{s.obj.split('#')[0]}\n{s.material}\n({s.proxy})", fontsize=6)
        ax.tick_params(labelsize=6)
        for r in s.rels:
            ax.axvspan(r.t_s, r.t_e, color={"pour": "#9ecae1", "wipe": "#c7e9c0", "cut": "#fdd0a2", "insert": "#dadaeb", "melt": "#fcbba1", "pour_ctx": "#deebf7"}.get(r.kind, "#d9d9d9"), alpha=.5, lw=0)
        card["objects"].append(dict(obj=s.obj, material=s.material, proxy=s.proxy,
                                    valid_frac=float(np.isfinite(s.q).mean()) if len(s.t) else 0))
        ev_tr, ev_un = resolve([e for e in evs if e.obj == s.obj], tau_c)
        for e, ok in [(e, True) for e in ev_tr] + [(e, False) for e in ev_un]:
            x = event_evidence(e, s, d["stats"])
            x.update(first_guess_cause=auto_attribution(x), trusted=ok)
            card["events"].append(x)
            col = "#c00" if ok else "#999"
            ax.axvline(e.t, color=col, lw=1)
            ax.text(e.t, ax.get_ylim()[1], e.pattern, fontsize=6, va="top", color=col)
    fig.axes[-1].set_xlabel("time (s)", fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / f"{stem}.png", dpi=150)
    plt.close(fig)
    score, cov = video_score(evs, conf, tau_c) if th is not None else (np.nan, {})
    card.update(verdict="unknown" if score != score else ("violation" if any(e["trusted"] for e in card["events"])
                                                          else "consistent"), checkable=sorted(chk))
    json.dump(card, open(out_dir / f"{stem}.json", "w"), indent=2, ensure_ascii=False, default=float)
    rows.append(dict(video=stem, subset=row["subset"], verdict=card["verdict"],
                     n_events=len(card["events"]), relations=";".join(r["kind"] for r in d["relations"]),
                     **{c: "" for c in ("분할_통과", "추적ID_통과", "깊이크기_통과", "상호작용_통과", "판정_통과", "메모")}))
pd.DataFrame(rows).to_csv(out_dir / "pilot_results.csv", index=False, encoding="utf-8-sig")
print(f"cards and pilot_results.csv in {out_dir}")
