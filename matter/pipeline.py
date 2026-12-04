"""One video -> material-aware object series (perception + measurement), saved per video.

Stage A (GPU): SAM 3.1 tracks for caption prompts (+ hand / stream / tool prompts), MoGe-3 point maps
               at 4 fps, RAFT flow between sampled frames.
Stage B (CPU): existence transitions (persistent / transient), rigid a³ with background scale fix,
               liquid h/H, interaction relations, confidences -> list[ObjSeries] + quality stats.
Raw perception outputs are kept small (bit-packed downsampled masks, sparse 3D samples).
"""
from __future__ import annotations
import pickle
import time
from pathlib import Path
import numpy as np

from .video import read_frames
from .perception.prompts import build_prompts, STREAM_PROMPT, CONTAINERS, TAPS
from .perception.sam3_tracker import to_tracks
from .measure.existence import detect_transitions, occlusion_flags
from .measure.rigid import rigid_quantity
from .measure.liquid import fill_level, container_geometry
from .measure.interaction import detect_pour, detect_wipe, detect_cut
from .engine.series import ObjSeries, Disc, Rel

FOODS = {"apple", "orange", "lemon", "potato", "onion", "egg", "tomato", "carrot", "banana", "broccoli",
         "garlic", "bread", "meat", "cheese", "noodles", "lettuce"}
TOOL_PROMPTS = {"hand", "sponge", "cloth", "rag", "towel", "knife", "faucet", STREAM_PROMPT}


class Models:
    """Lazily constructed frozen models (one set per GPU process)."""

    def __init__(self, cfg):
        self.cfg = cfg
        self._sam = self._moge = self._raft = None

    @property
    def sam(self):
        if self._sam is None:
            from .perception.sam3_tracker import Sam3Tracker
            self._sam = Sam3Tracker(self.cfg)
        return self._sam

    @property
    def moge(self):
        if self._moge is None:
            from .perception.geometry import MoGe3
            self._moge = MoGe3(self.cfg)
        return self._moge

    @property
    def raft(self):
        if self._raft is None:
            from .perception.flow import RAFT
            self._raft = RAFT(self.cfg)
        return self._raft


# ------------------------------------------------------------------ stage A
def perceive(row, models: Models, cfg) -> dict:
    t0 = time.time()
    prompts = build_prompts(row["caption"])
    all_prompts = prompts["objects"] + [p for p in prompts["extra"] if p not in prompts["objects"]]
    sam = models.sam.track(row["video_path"], all_prompts, downsample=4)
    t_sam = time.time() - t0
    frames, times, fps, idx = read_frames(row["video_path"], fps=cfg["perception"]["moge"]["fps"])
    t1 = time.time()
    geo = [models.moge.infer(f) for f in frames]
    t_moge = time.time() - t1
    t2 = time.time()
    flows = [models.raft.flow(frames[i], frames[i + 1]) for i in range(len(frames) - 1)]
    t_raft = time.time() - t2
    n_native = int(round(times[-1] * fps)) + 1 if len(times) else 0
    return dict(prompts=prompts, sam=sam, times=times, frame_idx=idx, fps=fps, n_native=n_native,
                points=[g["points"].astype(np.float16) for g in geo], valid=[g.get("mask", np.ones(g["points"].shape[:2], bool)) for g in geo],
                flows=[f.astype(np.float16) for f in flows], frame_shape=frames.shape[1:3],
                timing=dict(sam=t_sam, moge=t_moge, raft=t_raft, total=time.time() - t0))


# ------------------------------------------------------------------ stage B helpers
def _resize_mask(m, shape):
    import cv2
    return cv2.resize(m.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)


def _propagate(yx, flows_from, scale, shape):
    """Move pixel coordinates through a chain of flows (flow computed at `scale` of the frame)."""
    pts = yx.astype(float)
    for f in flows_from:
        fy = np.clip((pts[:, 0] * scale).astype(int), 0, f.shape[0] - 1)
        fx = np.clip((pts[:, 1] * scale).astype(int), 0, f.shape[1] - 1)
        d = f[fy, fx].astype(float) / scale
        pts[:, 1] += d[:, 0]
        pts[:, 0] += d[:, 1]
    pts[:, 0] = np.clip(pts[:, 0], 0, shape[0] - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, shape[1] - 1)
    return pts.astype(int)


def measure(row, P: dict, cfg) -> dict:
    """Stage B: build ObjSeries for audited objects."""
    M, I = cfg["measure"], cfg["interaction"]
    rng = np.random.default_rng(M["seed"])
    fps, T = P["fps"], P["n_native"]
    tracks = to_tracks(P["sam"], T, cfg["perception"]["sam3"]["min_area_frac"])
    prompts = P["prompts"]
    shape = tuple(P["frame_shape"])
    S_idx = P["frame_idx"]                          # native indices of sampled frames
    ts = P["times"]
    scale = cfg["perception"]["raft"]["scale"]

    audited = [k for k, tr in enumerate(tracks) if tr["prompt"] not in TOOL_PROMPTS]
    by_prompt = {}
    for k, tr in enumerate(tracks):
        by_prompt.setdefault(tr["prompt"], []).append(k)

    def mask_at(k, t_native):
        m = tracks[k]["masks"].get(int(t_native))
        return None if m is None else _resize_mask(m, shape)

    # union of all object masks per sampled frame (for background sampling)
    union = []
    for t in S_idx:
        u = np.zeros(shape, bool)
        for k in range(len(tracks)):
            m = mask_at(k, t)
            if m is not None:
                u |= m
        union.append(u)

    # ---------------- background registration per sampled frame (shared by all rigid objects)
    bg_ok = np.zeros(len(S_idx), bool)
    bg_ref = None
    if len(S_idx):
        free = ~union[0] & P["valid"][0]
        ys, xs = np.nonzero(free)
        if len(ys) >= 50:
            k = rng.choice(len(ys), size=min(400, len(ys)), replace=False)
            bg_ref = np.stack([ys[k], xs[k]], 1)

    # ---------------- per-object series
    objs, stats_track, unknown_cnt, present_cnt, flicker = [], [], 0, 0, 0
    occl_ratio = []
    for k in audited:
        tr = tracks[k]
        mat = prompts["material"].get(tr["prompt"], "unknown")
        present_native = tr["area"] > 0
        others = [tracks[j]["masks"] for j in range(len(tracks)) if j != k]
        occ = occlusion_flags(tr["masks"], others, T)
        occl_ratio.append(float(occ[~present_native].mean()) if (~present_native).any() else 0.0)
        # re-segmentation evidence: same-prompt detections (other ids) overlapping the last location
        reseg = np.zeros(T, np.float32)
        last_box = None
        for t in range(T):
            if present_native[t]:
                last_box = tr["box"][t]
                continue
            if last_box is None:
                continue
            for j in by_prompt.get(tr["prompt"], []):
                if j == k or tracks[j]["area"][t] <= 0:
                    continue
                b = tracks[j]["box"][t]
                ix = max(0, min(last_box[0] + last_box[2], b[0] + b[2]) - max(last_box[0], b[0]))
                iy = max(0, min(last_box[1] + last_box[3], b[1] + b[3]) - max(last_box[1], b[1]))
                if ix * iy > 0.3 * last_box[2] * last_box[3]:
                    reseg[t] = max(reseg[t], np.nan_to_num(tracks[j]["prob"][t]))
        trans = detect_transitions(present_native, fps, tr["box"], occ, reseg, M["edge_frac"],
                                   M["persistent_check_s"], M["min_gap_frames"])
        runs = np.diff(np.concatenate([[0], present_native.astype(int), [0]]))
        flicker += int(max(0, (runs == 1).sum() - 1 - sum(1 for d in trans if d.kind == "appear")))
        disc = [Disc(d.kind, d.t_index / fps, (d.gap_end if d.gap_end else d.t_index) / fps + (0 if d.transient else M["persistent_check_s"]),
                     d.verified, d.transient, d.c_meas) for d in trans]

        # samples at measurement rate
        area = np.array([tr["area"][t] if t < T else 0.0 for t in S_idx], np.float32)
        present = area > 0
        c_trk = np.array([np.nan_to_num(tr["prob"][t]) if t < T else 0.0 for t in S_idx], np.float32)
        q = np.full(len(S_idx), np.nan, np.float32)
        c_meas = np.zeros(len(S_idx), np.float32)
        series_mat = mat

        if mat == "rigid" and bg_ref is not None:
            first = int(np.argmax(present)) if present.any() else None
            if first is not None:
                m0 = mask_at(k, S_idx[first])
                ys, xs = np.nonzero(m0 & P["valid"][first])
                if len(ys) >= 20:
                    kk = rng.choice(len(ys), size=min(200, len(ys)), replace=False)
                    obj_ref_px = np.stack([ys[kk], xs[kk]], 1)
                    bg0 = _propagate(bg_ref, P["flows"][:first], scale, shape)
                    pts0 = P["points"][first].astype(float)
                    ref_bg3, ref_ob3 = pts0[bg0[:, 0], bg0[:, 1]], pts0[obj_ref_px[:, 0], obj_ref_px[:, 1]]
                    for i in range(first, len(S_idx)):
                        if not present[i]:
                            continue
                        bgi = _propagate(bg0, P["flows"][first:i], scale, shape)
                        obi = _propagate(obj_ref_px, P["flows"][first:i], scale, shape)
                        mi = mask_at(k, S_idx[i])
                        keep_o = mi[obi[:, 0], obi[:, 1]] if mi is not None else np.zeros(len(obi), bool)
                        keep_b = ~union[i][bgi[:, 0], bgi[:, 1]]
                        pts = P["points"][i].astype(float)
                        res = rigid_quantity(ref_bg3[keep_b], pts[bgi[keep_b, 0], bgi[keep_b, 1]],
                                             ref_ob3[keep_o], pts[obi[keep_o, 0], obi[keep_o, 1]],
                                             M["ransac_iters"], M["ransac_inlier_px"], rng=rng)
                        bg_ok[i] |= res["valid"]
                        if res["valid"]:
                            q[i] = res["q"]
                            c_meas[i] = min(res["bg_inlier"], res["obj_inlier"])
        elif mat == "liquid":
            # find the container: rigid track overlapping the liquid most
            cont = None
            best = 0
            for j in range(len(tracks)):
                if tracks[j]["prompt"] not in CONTAINERS:
                    continue
                ov = sum((tr["masks"][t] & tracks[j]["masks"][t]).sum() for t in tr["masks"] if t in tracks[j]["masks"]
                         and tr["masks"][t].shape == tracks[j]["masks"][t].shape)
                if ov > best:
                    best, cont = ov, j
            stream_k = by_prompt.get(STREAM_PROMPT, [])
            if cont is None:
                series_mat = "liquid_surface"
                q = area.copy()
                q[~present] = np.nan
                c_meas = present.astype(np.float32)
            else:
                for i, t in enumerate(S_idx):
                    cm, lm = mask_at(cont, t), mask_at(k, t)
                    if cm is None:
                        continue
                    sm = None
                    for s in stream_k:
                        x = mask_at(s, t)
                        sm = x if sm is None else (sm | x if x is not None else sm)
                    lv = fill_level(cm, lm if lm is not None else np.zeros(shape, bool), sm, M["tilt_max_deg"])
                    if lv["valid"]:
                        q[i], c_meas[i] = lv["q"], lv["col_frac"] if lv["reason"] == "ok" else 1.0
        else:
            c_meas = present.astype(np.float32)   # existence-only materials

        present_cnt += int(present.sum())
        unknown_cnt += int((present & ~np.isfinite(q)).sum()) if series_mat in ("rigid", "liquid") else 0
        stats_track.append(present_native.mean())
        objs.append(ObjSeries(row["video_id"], tr["prompt"] + f"#{tr['obj_id']}", series_mat, ts.astype(float), q, area,
                              present, c_trk, c_meas, disc))

    # ---------------- interactions (evidence separate from outcome, plan §4.2)
    rel_log = interactions(row, tracks, prompts, objs, audited, P, cfg, T, fps, shape)

    stats = dict(track_success=float(np.mean([s > 0.5 for s in stats_track])) if stats_track else 0.0,
                 occlusion_ratio=float(np.mean(occl_ratio)) if occl_ratio else 0.0,
                 flicker_segments=float(flicker),
                 unknown_ratio=float(unknown_cnt / max(present_cnt, 1)),
                 bg_fail_ratio=float(1 - bg_ok.mean()) if len(bg_ok) else 1.0)
    H, W = shape
    boxes = [tracks[k]["box"] for k in audited]
    pvb = dict(boxes_px=[np.c_[b[:, 0] * W, b[:, 1] * H, (b[:, 0] + b[:, 2]) * W, (b[:, 1] + b[:, 3]) * H] for b in boxes],
               areas_px=np.array([tracks[k]["area"] * H * W for k in audited]).reshape(len(audited), T),
               frame_area=float(H * W))
    return dict(objs=objs, stats=stats, duration=float(ts[-1]) if len(ts) else 0.0,
                relations=rel_log, pvb=pvb, timing=P.get("timing", {}))


def save(out: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(out, f)


def load(path: Path) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


# ------------------------------------------------------------------ interactions
def _overlap(ma: dict, mb: dict) -> int:
    return int(sum((ma[t] & mb[t]).sum() for t in ma if t in mb and ma[t].shape == mb[t].shape))


def interactions(row, tracks, prompts, objs, audited, P, cfg, T, fps, shape) -> list[dict]:
    """Detect pour / wipe / cut relations on the tracker's mask grid and attach them, with role signs,
    to the audited object series. Returns a log of all relations (for diagnostics and pilot cards)."""
    I = cfg["interaction"]
    by_prompt: dict = {}
    for k, tr in enumerate(tracks):
        by_prompt.setdefault(tr["prompt"], []).append(k)
    mask_shape = next((m.shape for tr in tracks for m in tr["masks"].values()), None)
    if mask_shape is None:
        return []
    diag = float(np.hypot(*mask_shape))
    ratio = mask_shape[0] / shape[0]                         # mask grid / full frame
    fscale = cfg["perception"]["raft"]["scale"] / ratio       # flow grid / mask grid
    S_idx = P["frame_idx"]
    flows = {int(S_idx[i]): f.astype(np.float32) for i, f in enumerate(P.get("flows", []))}
    import cv2
    depth = {int(S_idx[i]): cv2.resize(p[..., 2].astype(np.float32), (mask_shape[1], mask_shape[0]),
                                        interpolation=cv2.INTER_NEAREST) for i, p in enumerate(P.get("points", []))}

    containers = {k: tracks[k]["masks"] for k, tr in enumerate(tracks) if tr["prompt"] in CONTAINERS}
    taps = {k: tracks[k]["masks"] for k, tr in enumerate(tracks) if tr["prompt"] in TAPS}
    stream_ids = by_prompt.get(STREAM_PROMPT, [])
    stream, sprob = None, None
    if stream_ids:
        stream = {}
        sprob = np.full(T, np.nan)
        for s in stream_ids:
            for t, m in tracks[s]["masks"].items():
                stream[t] = m if t not in stream else (stream[t] | m)
            sprob = np.fmax(sprob, tracks[s]["prob"][:T])
    log = []
    obj_of = {k: objs[i] for i, k in enumerate(audited)}

    # liquid track -> its container (largest mask overlap over the video)
    liquids = [k for k in audited if obj_of[k].material.startswith("liquid")]
    holder = {}
    for k in liquids:
        ov = {c: _overlap(tracks[k]["masks"], m) for c, m in containers.items()}
        if ov and max(ov.values()) > 0:
            holder[k] = max(ov, key=ov.get)

    # pour
    if containers and (stream is not None or flows):
        rels = detect_pour(stream, containers, T, fps, taps=taps, stream_prob=sprob, flows=flows if stream is None else None,
                           flow_scale=fscale, tilt_min=I["tilt_min_deg"], min_s=I["pour_min_stream_s"],
                           gap_s=I["gap_s"], flow_only_c=I["flow_only_c"])
        for r in rels:
            log.append(dict(kind="pour", src=None if r.src is None else tracks[r.src]["prompt"],
                            dst=tracks[r.dst]["prompt"], t_s=r.t_s, t_e=r.t_e, c=r.c, evidence=r.evidence))
            for k, c in holder.items():
                sign = +1 if c == r.dst else (-1 if r.src is not None and c == r.src else 0)
                if sign:
                    obj_of[k].rels.append(Rel("pour", sign, r.t_s, r.t_e, r.c))
            # a sink container without a tracked liquid gets the relation too (existence / area checks)
            if r.dst in obj_of:
                obj_of[r.dst].rels.append(Rel("pour", +1, r.t_s, r.t_e, r.c))

    # wipe: tool on a liquid (surface spill or container liquid)
    for tool in ("sponge", "cloth", "rag", "towel", "hand"):
        for s in by_prompt.get(tool, []):
            for k in liquids:
                rels = detect_wipe(tracks[s]["masks"], tracks[k]["masks"], T, fps, depth=depth,
                                   depth_rel=I["wipe_depth_rel"], motion_min=I["tool_motion_min"], diag=diag,
                                   min_s=I["pour_min_stream_s"], gap_s=I["gap_s"], dst=k)
                for r in rels:
                    obj_of[k].rels.append(Rel("wipe", -1, r.t_s, r.t_e, r.c))
                    log.append(dict(kind="wipe", src=tool, dst=tracks[k]["prompt"], t_s=r.t_s, t_e=r.t_e, c=r.c))

    # cut: knife through a rigid / deformable object
    for s in by_prompt.get("knife", []):
        for k in audited:
            if obj_of[k].material not in ("rigid", "deformable") or tracks[k]["prompt"] == "knife":
                continue
            rels = detect_cut(tracks[s]["masks"], tracks[k]["masks"], T, fps, flows=flows, flow_scale=fscale,
                              min_s=I["cut_min_s"], gap_s=I["gap_s"], dst=k)
            for r in rels:
                obj_of[k].rels.append(Rel("cut", 0, r.t_s, r.t_e, r.c))
                log.append(dict(kind="cut", src="knife", dst=tracks[k]["prompt"], t_s=r.t_s, t_e=r.t_e, c=r.c))

    # contexts outside pour / wipe / cut make the involved objects Unknown (plan §4.2)
    cap = (row.get("caption") or "").lower()
    span = (0.0, float(P["times"][-1]) if len(P["times"]) else 0.0)
    for k in audited:
        o, name = obj_of[k], tracks[k]["prompt"]
        if any(w in cap for w in ("melt", "dissolv", "boil", "heat", "thaw", "freez")) and \
                (o.material.startswith("liquid") or name in ("ice cube", "ice")):
            o.unknown_context.append(span)
        if any(w in cap for w in ("eat", "bite", "chew")) and name in FOODS:
            o.unknown_context.append(span)
        if any(w in cap for w in ("mix", "stir", "whisk", "blend")) and o.material.startswith("liquid"):
            o.unknown_context.append(span)
    return log
