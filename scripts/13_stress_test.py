"""Known-answer stress tests: is a 'violation' a perception error? (plan §5.5, extension)

On normal (CN) dev videos we create inputs whose correct answer is known, run the unchanged pipeline and score:
  zoom     progressive 1.0->1.3 centre zoom      expect rigid |log q| small, no trusted V1/V2
  jitter   MoGe points × per-frame random scale  expect rigid |log q| small (background registration)
  occlude  0.5 s untracked grey patch on object  expect no trusted V1/V5 there (Unknown or nothing)
  erase    object inpainted away from mid-video  expect trusted V1 within ±0.5 s on that object
Only train/val CN videos are used by default (never test). Column `input`: "rgb" = the video was changed and
perception re-run; "stored" = only the stored perception output was changed (pre-registration 12/07 §7.5).
"""
import copy
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from _common import parser, setup, videos, work_dir, wd
from matter.pipeline import Models, perceive, measure, TOOL_PROMPTS
from matter.video import read_frames
from matter.engine.rules import run_objects
from matter import diagnostics as D

p = parser(__doc__)
p.add_argument("--n", type=int, default=30)
p.add_argument("--split", default="val")
p.add_argument("--tau-c", type=float, default=0.5)
a, cfg = setup(p)
import pickle  # noqa: E402
import cv2  # noqa: E402
th = pickle.load(open(wd(cfg, "calib") / "thresholds_mat.pkl", "rb"))
V = videos(cfg)
V = V[(V.subset == "CN") & (V.split == a.split) & (V.video_path.fillna("") != "")].sample(frac=1, random_state=0)
M = Models(cfg)
tol = cfg["eval"]["match_tolerance_s"]
rows = []


def run(row, P=None):
    P = P or perceive(row, M, cfg)
    out = measure(row, P, cfg)
    ev = run_objects(out["objs"], th, cfg, "R-full")[0]
    return P, out, ev


for _, row in V.head(a.n).iterrows():
    try:
        P0, out0, ev0 = run(row)
        frames, times, fps, _ = read_frames(row["video_path"])
        T, H, W = frames.shape[:3]
        tracks = [t for t in P0["tracks"] if t["prompt"] not in TOOL_PROMPTS]
        rigid = [t for t in tracks if out0 and any(o.obj.startswith(t["prompt"]) and o.material == "rigid" for o in out0["objs"])]
        base = dict(video_id=row["video_id"], base_trusted=len(D.trusted(ev0, a.tau_c)),
                    base_q_err=D.rigid_q_error(out0["objs"]))
        with tempfile.TemporaryDirectory() as tmp:
            # zoom
            f = str(Path(tmp) / "zoom.mp4")
            D.write_video(D.zoom(frames), f, fps)
            _, o, ev = run(dict(row, video_path=f))
            rows.append(dict(base, test="zoom", input="rgb", q_err=D.rigid_q_error(o["objs"]),
                             false_trusted=len(D.trusted(ev, a.tau_c, ("V1", "V2")))))
            # jitter
            P1 = dict(P0)
            P1["points"] = D.jitter_points(P0["points"], 0.1, seed=0)
            _, o, ev = run(row, P1)
            rows.append(dict(base, test="jitter", input="stored", q_err=D.rigid_q_error(o["objs"]),
                             false_trusted=len(D.trusted(ev, a.tau_c, ("V1", "V2")))))
            if rigid:
                tr = max(rigid, key=lambda t: t["area"].sum())
                mid = T // 2
                ts = [t for t in sorted(tr["masks"]) if t >= mid] or sorted(tr["masks"])
                b = tr["box"][ts[0]]
                box = (b[0] * W, b[1] * H, (b[0] + b[2]) * W, (b[1] + b[3]) * H)
                t0, t1 = ts[0], min(T, ts[0] + int(0.5 * fps))
                f = str(Path(tmp) / "occ.mp4")
                D.write_video(D.occlude(frames, box, t0, t1), f, fps)
                _, o, ev = run(dict(row, video_path=f))
                bad = D.trusted([e for e in ev if e.obj.startswith(tr["prompt"])], a.tau_c, ("V1", "V5"),
                                t0 / fps - tol, t1 / fps + cfg["measure"]["persistent_check_s"])
                rows.append(dict(base, test="occlude", input="rgb", false_trusted=len(bad)))
                full = {t: cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
                        for t, m in tr["masks"].items()}
                f = str(Path(tmp) / "erase.mp4")
                D.write_video(D.erase(frames, full, t0), f, fps)
                _, o, ev = run(dict(row, video_path=f))
                hit = D.trusted([e for e in ev if e.obj.startswith(tr["prompt"])], a.tau_c, ("V1",),
                                t0 / fps - tol, t0 / fps + tol)
                rows.append(dict(base, test="erase", input="rgb", detected=bool(hit)))
    except Exception as e:  # noqa: BLE001
        rows.append(dict(video_id=row["video_id"], test="error", error=repr(e)))
df = pd.DataFrame(rows)
df.to_csv(wd(cfg, "results") / "stress_test.csv", index=False)
summ = df[df.test != "error"].groupby("test").agg(
    n=("video_id", "nunique"), median_q_err=("q_err", "median"),
    videos_with_false_trusted=("false_trusted", lambda x: float((x > 0).mean()) if x.notna().any() else np.nan),
    recall=("detected", lambda x: float(x.mean()) if x.notna().any() else np.nan))
print(summ.to_string())
print("errors:", int((df.test == "error").sum()))
