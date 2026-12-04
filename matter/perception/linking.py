"""ID linking across tracker breaks and re-detection passes (plan §4.1 "물체 생성·소멸 처리" 1–2, A5).

Within one name (prompt) only:
  1. re-detection masks that coincide with an existing track (mask IoU > iou_same on shared frames) are
     merged into it; frames where only the re-detection saw the object fill tracker dropouts.
  2. a track that ends and another that starts within `max_gap_s` are linked by Hungarian matching on
        cost = (1 − IoU(last mask, first mask)) + w_pos · ‖constant-velocity prediction − first centre‖ / diag
               + w_app · (1 − cos(DINOv2(last crop), DINOv2(first crop)))
     Two identical cups cannot be told apart by appearance, hence the position / motion terms.
  c_trk on the first frame after a link is min(tracker score, link score), link score = min(IoU, appearance sim).
"""
from __future__ import annotations
import numpy as np


def _iou(a, b):
    if a is None or b is None or a.shape != b.shape:
        return 0.0
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0


def _centre(box):
    return np.array([box[0] + box[2] / 2, box[1] + box[3] / 2])


def _ends(tr):
    ts = np.where(tr["area"] > 0)[0]
    return (int(ts[0]), int(ts[-1])) if len(ts) else (None, None)


def _merge_into(a, b, link=1.0):
    for t, m in b["masks"].items():
        if t not in a["masks"]:
            a["masks"][t] = m
            for k in ("area", "prob", "tracker_prob", "c_trk"):
                a[k][t] = b[k][t]
            a["box"][t] = b["box"][t]
            a["link_score"][t] = link
    a.setdefault("merged_from", []).append(b["obj_id"])


def link_tracks(tracks: list[dict], fps: float, emb: dict | None = None, *, iou_same: float = 0.5,
                max_gap_s: float = 1.0, w_pos: float = 1.0, w_app: float = 1.0, max_cost: float = 1.6) -> list[dict]:
    """tracks: output of sam3_tracker.to_tracks; emb: {(obj_id, 'first'|'last'): unit vector} (optional)."""
    from scipy.optimize import linear_sum_assignment
    out = []
    for name in sorted({t["prompt"] for t in tracks}):
        group = [t for t in tracks if t["prompt"] == name]
        main = [t for t in group if str(t["obj_id"]).startswith("m")]
        red = [t for t in group if not str(t["obj_id"]).startswith("m")]
        # 1. fold re-detections into the tracks they coincide with
        for r in red:
            best, bi = 0.0, None
            for i, m in enumerate(main):
                shared = set(r["masks"]) & set(m["masks"])
                if shared:
                    v = np.mean([_iou(r["masks"][t], m["masks"][t]) for t in shared])
                    if v > best:
                        best, bi = v, i
            if bi is not None and best >= iou_same:
                _merge_into(main[bi], r, 1.0)
            else:
                main.append(r)
        # 2. Hungarian linking of track ends to later track starts (repeat until no more links)
        changed = True
        while changed and len(main) > 1:
            changed = False
            ends = [(i, *_ends(t)) for i, t in enumerate(main)]
            A = [e for e in ends if e[2] is not None]
            B = [e for e in ends if e[1] is not None]
            C = np.full((len(A), len(B)), np.inf)
            parts = {}
            for ia, (i, _, ea) in enumerate(A):
                ta = main[i]
                prev = [t for t in range(max(0, ea - 3), ea) if ta["area"][t] > 0]
                vel = (_centre(ta["box"][ea]) - _centre(ta["box"][prev[0]])) / max(ea - prev[0], 1) if prev else np.zeros(2)
                for ib, (j, sb, _) in enumerate(B):
                    if i == j or sb <= ea or (sb - ea) / fps > max_gap_s:
                        continue
                    tb = main[j]
                    if set(ta["masks"]) & set(tb["masks"]):
                        continue
                    iou = _iou(ta["masks"][ea], tb["masks"][sb])
                    pred = _centre(ta["box"][ea]) + vel * (sb - ea)
                    dpos = float(np.linalg.norm(pred - _centre(tb["box"][sb])))       # normalised coords
                    sim = 1.0
                    if emb and (ta["obj_id"], "last") in emb and (tb["obj_id"], "first") in emb:
                        sim = float(np.clip(emb[(ta["obj_id"], "last")] @ emb[(tb["obj_id"], "first")], -1, 1))
                    C[ia, ib] = (1 - iou) + w_pos * dpos + w_app * (1 - sim)
                    parts[(ia, ib)] = min(max(iou, 1 - dpos), sim)
            if not np.isfinite(C).any():
                break
            Cf = np.where(np.isfinite(C), C, 1e6)
            rows, cols = linear_sum_assignment(Cf)
            drop = set()
            for ia, ib in zip(rows, cols):
                if C[ia, ib] <= max_cost:
                    i, j = A[ia][0], B[ib][0]
                    if i in drop or j in drop:
                        continue
                    _merge_into(main[i], main[j], parts[(ia, ib)])
                    drop.add(j)
                    changed = True
            main = [t for k, t in enumerate(main) if k not in drop]
        for t in main:
            t["c_trk"] = np.minimum(t["c_trk"], np.where(t["area"] > 0, t["link_score"], 1.0)).astype(np.float32)
        out += main
    return out


def endpoint_crops(frames_native: np.ndarray, tracks: list[dict], downsample: int, pad: float = 0.1):
    """Crops of each track's first and last frame for appearance embeddings."""
    H, W = frames_native.shape[1:3]
    crops, keys = [], []
    for tr in tracks:
        s, e = _ends(tr)
        for which, t in (("first", s), ("last", e)):
            if t is None or t >= len(frames_native):
                continue
            x, y, w, h = tr["box"][t]
            if not np.all(np.isfinite([x, y, w, h])):
                continue
            x0, y0 = int(max((x - pad * w) * W, 0)), int(max((y - pad * h) * H, 0))
            x1, y1 = int(min((x + w * (1 + pad)) * W, W)), int(min((y + h * (1 + pad)) * H, H))
            if x1 - x0 >= 4 and y1 - y0 >= 4:
                crops.append(frames_native[t, y0:y1, x0:x1])
                keys.append((tr["obj_id"], which))
    return crops, keys
