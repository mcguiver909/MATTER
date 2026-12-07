"""Human reference for liquid level (pre-registration 12/07 §7.1): windows to mark by hand, with the code's verdict hidden.

  python scripts/22_level_windows.py $S --names work/failure_frames_liq/reasons.csv

For each listed video (CN-train container-liquid videos of the failure-frame analysis) it takes 0.5 s windows of
every liquid object from the per-frame level trace, both windows where the code returned a level at both ends and
windows it refused, and samples up to --per windows per video (half each, spread over time). Output in
work/level_windows/:
  index.html + windows.js + frames/<wid>_a.jpg, <wid>_b.jpg   -> the marking page (zip these and open index.html)
  windows.csv                                                   -> public list (no code result)
  windows_key.csv                                               -> the code's verdict and values: KEEP ON THE SERVER
A yellow box marks the liquid object; the code's level and its decision are not shown. Window order is shuffled.
"""
import json
import random
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from _common import parser, setup, videos, work_dir, wd
from matter.pipeline import load, _legacy_tracks

OK_CH = {"ok": "abs", "rel": "rel", "topdown": "area"}


def base(r):
    return r.split(":")[0]


def channel(r):
    return OK_CH.get(base(r), "-")


def windows_for(frames: list[int], reasons: dict, fps: float, W: float):
    """Non-overlapping windows (fa, fb) on the measurement frames, fb the frame nearest to fa + W."""
    frames = sorted(frames)
    if len(frames) < 2:
        return []
    arr = np.asarray(frames)
    step = np.median(np.diff(arr)) if len(arr) > 1 else 1
    out, i = [], 0
    while i < len(arr):
        fa = int(arr[i])
        j = int(np.argmin(abs(arr - (fa + W * fps))))
        fb = int(arr[j])
        if fb > fa and abs(fb - (fa + W * fps)) <= step / 2 + 1e-6:
            both = channel(reasons[fa]) != "-" and channel(reasons[fb]) != "-"
            out.append((fa, fb, "measured" if both else "refused"))
            i = j
        else:
            i += 1
    return out


def spread(items, n):
    if len(items) <= n:
        return list(items)
    idx = np.linspace(0, len(items) - 1, n).round().astype(int)
    return [items[k] for k in idx]


def sample(cands, per):
    """Up to per//2 measured and per//2 refused windows; fill from the other kind when one is short."""
    m = [c for c in cands if c[-1] == "measured"]
    r = [c for c in cands if c[-1] == "refused"]
    h = per // 2
    take_m, take_r = spread(m, min(h, len(m))), spread(r, min(h, len(r)))
    rest = per - len(take_m) - len(take_r)
    if rest > 0:
        pool = [c for c in (m if len(m) > len(take_m) else r) if c not in take_m + take_r]
        (take_m if len(m) > len(take_m) else take_r).extend(spread(pool, rest))
    return sorted(take_m + take_r, key=lambda c: (c[0], c[1]))


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--names", required=True, help="text file (one name per line) or CSV with a 'video' column")
    p.add_argument("--series", default="series")
    p.add_argument("--raw", default="raw")
    p.add_argument("--out", default="level_windows")
    p.add_argument("--W", type=float, default=0.5)
    p.add_argument("--per", type=int, default=6, help="windows per video")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--subset", default="CN")
    p.add_argument("--split", default="train")
    a, cfg = setup(p)
    import cv2  # noqa: E402

    nf = Path(a.names)
    names = (pd.read_csv(nf)["video"].astype(str).tolist() if nf.suffix == ".csv"
             else [x.strip() for x in nf.read_text().splitlines() if x.strip()])
    V = videos(cfg)
    V["short"] = V["filename"].astype(str).str.slice(0, 40) if "filename" in V else V.video_id
    sel = V[V.short.isin(names) | V.video_id.isin(names)]
    # one file name can belong to several index rows; keep only the processed CN-train ones (never val/test here)
    sel = sel[(sel["subset"] == a.subset) & (sel["split"] == a.split)]
    missing = set(names) - set(sel.short) - set(sel.video_id)
    if missing:
        print("not found in the index:", sorted(missing))
    out_dir = wd(cfg, a.out)
    (out_dir / "frames").mkdir(parents=True, exist_ok=True)
    raw_dir, ser_dir = work_dir(cfg, a.raw), work_dir(cfg, a.series)

    rows = []
    for _, v in sel.iterrows():
        vid = v.video_id
        sf = next((g for g in (ser_dir / f"{vid}.pkl", ser_dir / f"{vid}.pkl.gz") if g.exists()), None)
        rf = next((g for g in (raw_dir / f"{vid}.pkl", raw_dir / f"{vid}.pkl.gz") if g.exists()), None)
        if sf is None or rf is None:
            print("skip (not processed):", vid)
            continue
        d, P = load(sf), load(rf)
        if "tracks" not in P:
            P["tracks"] = _legacy_tracks(P, cfg)
        fps = float(P.get("fps", 30.0))
        tr = d["stats"].get("trace")
        if tr is None:
            raise SystemExit(f"{sf} has no per-frame reasons: re-run 05_remeasure.py with the current code first")
        by_obj = defaultdict(dict)
        for obj, t, r in tr["level"]:
            by_obj[obj][int(t)] = r
        qs = {o.obj: o for o in d["objs"]}
        cands = []
        for obj, reasons in by_obj.items():
            cands += [(obj, *w) for w in windows_for(list(reasons), reasons, fps, a.W)]
        picked = sample(cands, a.per)
        tracks = {f"{t_['prompt']}#{t_['obj_id']}": t_ for t_ in P["tracks"]}
        for obj, fa, fb, kind in picked:
            o = qs.get(obj)

            def q_at(f):
                if o is None or not len(o.t):
                    return np.nan
                i = int(np.argmin(abs(o.t - f / fps)))
                return float(o.q[i]) if abs(o.t[i] - f / fps) < 0.5 / fps + 1e-6 else np.nan
            rows.append(dict(video_id=vid, video=v.short, obj=obj, frame_a=fa, frame_b=fb, t_a=round(fa / fps, 3),
                             t_b=round(fb / fps, 3), reason_a=by_obj[obj][fa], reason_b=by_obj[obj][fb],
                             channel_a=channel(by_obj[obj][fa]), channel_b=channel(by_obj[obj][fb]), q_a=q_at(fa),
                             q_b=q_at(fb), category=kind, video_path=v.video_path, _track=tracks.get(obj)))

    random.Random(a.seed).shuffle(rows)
    pub = []
    for k, r in enumerate(rows, 1):
        wid = f"W{k:03d}"
        r["wid"] = wid
        cap = cv2.VideoCapture(str(r["video_path"]))
        for end in ("a", "b"):
            f = r[f"frame_{end}"]
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, fr = cap.read()
            if not ok:
                continue
            H, Wd = fr.shape[:2]
            t_ = r["_track"]
            if t_ is not None and t_["masks"]:
                ks = np.array(sorted(t_["masks"]))
                m = t_["masks"][int(ks[np.argmin(abs(ks - f))])]
                m = cv2.resize(m.astype(np.uint8), (Wd, H), interpolation=cv2.INTER_NEAREST)
                ys, xs = np.nonzero(m)
                if len(xs):
                    pad = int(0.25 * max(np.ptp(xs), np.ptp(ys))) + 8
                    cv2.rectangle(fr, (max(0, xs.min() - pad), max(0, ys.min() - pad)),
                                  (min(Wd - 1, xs.max() + pad), min(H - 1, ys.max() + pad)), (0, 220, 255), 3)
            s = 960 / max(Wd, 1)
            fr = cv2.resize(fr, (960, int(round(H * s))))
            cv2.imwrite(str(out_dir / "frames" / f"{wid}_{end}.jpg"), fr, [cv2.IMWRITE_JPEG_QUALITY, 90])
        cap.release()
        pub.append(dict(wid=wid, video=r["video"], obj=r["obj"].split("#")[0], t_a=r["t_a"], t_b=r["t_b"],
                        file_a=f"frames/{wid}_a.jpg", file_b=f"frames/{wid}_b.jpg"))

    key = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_") and k != "video_path"} for r in rows])
    key.to_csv(out_dir / "windows_key.csv", index=False)
    pd.DataFrame(pub).to_csv(out_dir / "windows.csv", index=False)
    (out_dir / "windows.js").write_text("const WINDOWS = " + json.dumps(pub, ensure_ascii=False) + ";\n", encoding="utf-8")
    tpl = Path(__file__).resolve().parents[1] / "docs" / "level_marking_template.html"
    (out_dir / "index.html").write_text(tpl.read_text(encoding="utf-8"), encoding="utf-8")
    if len(key):
        print(key.groupby("category").size().to_string())
    print(f"{len(pub)} windows from {key.video_id.nunique() if len(key) else 0} videos -> {out_dir}")
    print("zip for marking (the key stays here):  cd work && zip -qr level_windows.zip "
          f"{a.out}/index.html {a.out}/windows.js {a.out}/windows.csv {a.out}/frames")
