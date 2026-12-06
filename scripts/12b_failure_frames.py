"""Failure views: for each video, the frames where size or liquid level was NOT measured, with the reason.

  python scripts/12b_failure_frames.py $S --series series_pilot_v2 --raw raw_pilot_v1

Needs series written by the current measurement code (stats["trace"], per-frame reasons). Per video one PNG in
work/failure_frames/: for each failure reason up to --per frames (spread over time) plus one measured frame for
comparison. Drawn on the original frame:
  liquid level   liquid = blue fill, containers = green outline
  rigid size     the object = orange fill
  inserted / occluded: the overlapping objects = red outline;  edge: the touched frame borders = yellow
and a table of reason counts per video (edge split by side: T top, B bottom, L left, R right) in
work/failure_frames/reasons.csv.
"""
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
from _common import parser, setup, videos, work_dir, wd
from matter.pipeline import load, _legacy_tracks
from matter.perception.prompts import CONTAINERS

p = parser(__doc__)
p.add_argument("--series", default="series", help="measurement folder under work/")
p.add_argument("--raw", default="raw", help="raw perception folder under work/")
p.add_argument("--out", default="failure_frames", help="output folder under work/")
p.add_argument("--per", type=int, default=2, help="frames per failure reason")
p.add_argument("--only", default=None, help="comma-separated video_id prefixes")
a, cfg = setup(p)
import cv2  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

V = videos(cfg).set_index("video_id")
out_dir = wd(cfg, a.out)
raw_dir, ser_dir = work_dir(cfg, a.raw), work_dir(cfg, a.series)
OK = ("ok", "ok_fallback", "empty", "rel", "topdown")


def base(reason):
    return reason.split(":")[0]


def pick(items, per):
    """Up to `per` items spread over time."""
    items = sorted(items, key=lambda x: x[1])
    if len(items) <= per:
        return items
    idx = np.linspace(0, len(items) - 1, per).round().astype(int)
    return [items[i] for i in idx]


def read_frame(cap, t):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(t))
    ok, fr = cap.read()
    return cv2.cvtColor(fr, cv2.COLOR_BGR2RGB) if ok else None


def full(mask, shape):
    return cv2.resize(mask.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)


def outline(img, mask, color, w=3):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, cs, -1, color, w)


def fill(img, mask, color, alpha=0.45):
    img[mask] = (img[mask] * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)


def draw(fr, P, kind, obj, t, reason):
    img = fr.copy()
    H, W = img.shape[:2]
    by_name = {f"{tr['prompt']}#{tr['obj_id']}": tr for tr in P["tracks"]}
    tr = by_name.get(obj)
    if kind == "level":
        for tc in P["tracks"]:
            m = tc["masks"].get(int(t))
            if tc["prompt"] in CONTAINERS and m is not None:
                outline(img, full(m, (H, W)), (40, 200, 60), 3)
        if tr is not None and tr["masks"].get(int(t)) is not None:
            fill(img, full(tr["masks"][int(t)], (H, W)), (40, 110, 255))
    elif tr is not None and tr["masks"].get(int(t)) is not None:
        fill(img, full(tr["masks"][int(t)], (H, W)), (255, 140, 0))
    b = base(reason)
    if b in ("inserted", "occluded") and ":" in reason:
        names = set(reason.split(":", 1)[1].split(","))
        for tc in P["tracks"]:
            m = tc["masks"].get(int(t))
            if tc["prompt"] in names and m is not None:
                outline(img, full(m, (H, W)), (230, 30, 30), 4)
    if b == "edge":
        sides = reason.split(":", 1)[1] if ":" in reason else ""
        k = max(6, H // 60)
        if "T" in sides:
            img[:k] = (255, 220, 0)
        if "B" in sides:
            img[-k:] = (255, 220, 0)
        if "L" in sides:
            img[:, :k] = (255, 220, 0)
        if "R" in sides:
            img[:, -k:] = (255, 220, 0)
    return img


rows = []
files = sorted(ser_dir.glob("*.pkl"))
if a.only:
    pre = a.only.split(",")
    files = [f for f in files if any(f.stem.startswith(x) for x in pre)]
for f in files:
    vid = f.stem
    d = load(f)
    tr_ = d["stats"].get("trace")
    if tr_ is None:
        raise SystemExit(f"{f} has no per-frame reasons: re-run 05_remeasure.py with the current code first")
    raw_f = next((g for g in (raw_dir / f"{vid}.pkl", raw_dir / f"{vid}.pkl.gz") if g.exists()), None)
    if raw_f is None or vid not in V.index:
        print("skip (no raw or not in index):", vid)
        continue
    P = load(raw_f)
    if "tracks" not in P:
        P["tracks"] = _legacy_tracks(P, cfg)
    row = V.loc[vid]
    name = str(row.get("filename", vid))[:40]
    cnt = Counter()
    panels = []
    for kind in ("level", "rigid"):
        groups = defaultdict(list)
        for obj, t, r in tr_[kind]:
            groups[base(r)].append((obj, t, r))
            cnt[f"{kind}:{r if base(r) == 'edge' else base(r)}"] += 1
        fails = [g for g in groups if g not in OK]
        for g in sorted(fails, key=lambda g: -len(groups[g])):
            panels += [(kind, *x) for x in pick(groups[g], a.per)]
        oks = [x for g in OK for x in groups.get(g, [])]
        if oks:
            panels += [(kind, *x) for x in pick(oks, 1)]
    rows.append(dict(video=name, subset=row.get("subset", ""), **cnt))
    if not panels:
        continue
    panels = panels[:12]
    cap = cv2.VideoCapture(str(row["video_path"]))
    n = len(panels)
    cols = min(4, n)
    rws = int(np.ceil(n / cols))
    fig, axs = plt.subplots(rws, cols, figsize=(4.2 * cols, 2.9 * rws + 0.5), squeeze=False)
    for ax in axs.ravel():
        ax.axis("off")
    fps = float(P.get("fps", 30.0))
    for ax, (kind, obj, t, r) in zip(axs.ravel(), panels):
        fr = read_frame(cap, t)
        if fr is None:
            continue
        ax.imshow(draw(fr, P, kind, obj, t, r))
        col = "#1f7a1f" if base(r) in OK else "#b00020"
        ax.set_title(f"[{'level' if kind == 'level' else 'size'}] {obj}  t={t / fps:.1f}s\n{r}", fontsize=8, color=col)
    cap.release()
    lv = Counter(base(r) for _, _, r in tr_["level"])
    rg = Counter(base(r) for _, _, r in tr_["rigid"])
    fig.suptitle(f"{name}  ({row.get('subset', '')})   level: {dict(lv)}   size: {dict(rg)}", fontsize=8, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_dir / f"{name}.png", dpi=110)
    plt.close(fig)
    print("->", out_dir / f"{name}.png")

T = pd.DataFrame(rows).fillna(0)
T.to_csv(out_dir / "reasons.csv", index=False)
num = T.select_dtypes("number").sum().sort_values(ascending=False)
print("\nreason counts over all videos (frames):")
for k, v in num.items():
    print(f"  {k:40s} {int(v)}")
print("->", out_dir / "reasons.csv")
