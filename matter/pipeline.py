"""One video -> material-aware object series (perception + measurement), saved per video.

Stage A (GPU, `perceive`)
  SAM 3.1 tracks for caption prompts (+ hand / stream / tool prompts), best-visible start frame, optional
  0.5 s re-detection; Hungarian ID linking with IoU + constant-velocity position + DINOv2 appearance;
  CLIP material for caption nouns outside the lexicon; crop re-segmentation over every vanish / appear
  confirmation window; MoGe-3 point maps at 4 fps plus native fps within ±1 s of fast-change candidates;
  RAFT flow between consecutive measured frames.
Stage B (CPU, `measure`)
  existence transitions (persistent / transient, occlusion, leaving the frame, occlusion release),
  counts N_k(t) with U^N, rigid a³ with background scale fix (U^Q = 0 when registration fails), container
  liquid h/H (stream removed, column median, tilt and inserted-object checks), surface liquid 3D area,
  interaction relations (evidence only), unknown contexts -> list[ObjSeries] + quality stats.
Geometry is handled on a half-resolution grid (point maps and flow share it).
"""
from __future__ import annotations
import pickle
import re
import time
from pathlib import Path
import numpy as np

from .video import read_frames
from .perception.prompts import build_prompts, STREAM_PROMPT, CONTAINERS, TAPS, NOUN2MAT, GENERIC
from .perception.sam3_tracker import to_tracks
from .perception.linking import link_tracks, endpoint_crops
from .measure.existence import detect_transitions, occlusion_flags, present_runs
from .measure.rigid import rigid_quantity
from .measure.liquid import container_geometry, liquid_surface_row, volume_fraction, row_hull
from .measure.interaction import detect_pour, detect_wipe, detect_cut
from .measure.scale import frame_scale_series, common_mode_frames
from .measure.guards import (touches_border, merge_duplicate_containers, union_masks, assign_container,
                             mask_aspect, box_fill, border_sides, fill_mask_gaps, solidity, rim_width,
                             LEVEL_REASONS, in_front, is_support, surface_band_hit, column_fill, view_axis_angle)
from .engine.series import ObjSeries, Disc, Rel

FOODS = {"apple", "orange", "lemon", "potato", "onion", "egg", "tomato", "carrot", "banana", "broccoli",
         "garlic", "bread", "meat", "cheese", "noodles", "lettuce"}
TOOL_PROMPTS = {"hand", "sponge", "cloth", "rag", "towel", "knife", "faucet", STREAM_PROMPT}
GEO_SCALE = 0.5


class Models:
    """Lazily constructed frozen models (one set per GPU process)."""

    def __init__(self, cfg):
        self.cfg = cfg
        self._m = {}

    def _get(self, key, factory):
        if key not in self._m:
            self._m[key] = factory()
        return self._m[key]

    @property
    def sam(self):
        from .perception.sam3_tracker import Sam3Tracker
        return self._get("sam", lambda: Sam3Tracker(self.cfg))

    @property
    def moge(self):
        from .perception.geometry import MoGe3
        return self._get("moge", lambda: MoGe3(self.cfg))

    @property
    def raft(self):
        from .perception.flow import RAFT
        return self._get("raft", lambda: RAFT(self.cfg))

    @property
    def dino(self):
        from .perception.reid import DinoEmbedder
        return self._get("dino", lambda: DinoEmbedder(self.cfg))

    @property
    def clip(self):
        from .perception.reid import ClipMaterial
        return self._get("clip", lambda: ClipMaterial(self.cfg))


def _resize(m, shape, nearest=True):
    import cv2
    return cv2.resize(m.astype(np.uint8 if m.dtype == bool else m.dtype), (shape[1], shape[0]),
                      interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_AREA)


# ------------------------------------------------------------------ stage A
def _candidate_frames(tracks, T, fps, win_s):
    """Fast-change candidates from 2D signals (area jumps, track ends / starts) -> native frames ±win_s."""
    cand = set()
    w = int(round(win_s * fps))
    half = max(int(round(0.5 * fps)), 1)
    for tr in tracks:
        a = tr["area"]
        for s, e in present_runs(a > 0):
            if s > 0:
                cand.add(s)
            if e < T:
                cand.add(e - 1)
        for t in range(half, T):
            if a[t] > 0 and a[t - half] > 0 and abs(a[t] - a[t - half]) / max(a[t - half], 1e-6) > 0.25:
                cand.add(t)
    out = set()
    for c in cand:
        out.update(range(max(0, c - w), min(T, c + w + 1)))
    return out


def perceive(row, models: Models, cfg) -> dict:
    C = cfg["perception"]
    t0 = time.time()
    frames, times_all, fps, idx_all = read_frames(row["video_path"])            # native frames (RGB)
    T = len(frames)
    prompts = build_prompts(row["caption"], int(C["sam3"].get("max_prompts", 6)))
    all_prompts = prompts["objects"] + [p for p in prompts["extra"] if p not in prompts["objects"]]
    sam = models.sam.track(row["video_path"], all_prompts, T, fps, downsample=4, frames=frames)
    t_sam = time.time() - t0

    # ID linking (DINOv2 appearance at track endpoints)
    t1 = time.time()
    raw = to_tracks(sam, T, C["sam3"]["min_area_frac"])
    crops, keys = endpoint_crops(frames, raw, 4)
    emb = dict(zip(keys, models.dino.embed(crops))) if crops else {}
    tracks = link_tracks(raw, fps, emb, max_gap_s=cfg["measure"]["persistent_check_s"])
    n_switch = max(0, len(raw) - len(tracks))

    # CLIP material for nouns outside the lexicon (best-visible crop of the largest track)
    for name, mat in list(prompts["material"].items()):
        if mat != "unknown":
            continue
        cand = [tr for tr in tracks if tr["prompt"] == name]
        if not cand:
            continue
        tr = max(cand, key=lambda x: x["area"].sum())
        t = int(np.argmax(tr["area"] * np.nan_to_num(tr["c_trk"])))
        x, y, w, h = tr["box"][t]
        H, W = frames.shape[1:3]
        crop = frames[t, int(y * H):int((y + h) * H) + 1, int(x * W):int((x + w) * W) + 1]
        if crop.size:
            prompts["material"][name] = models.clip.classify(crop)
    t_link = time.time() - t1

    # crop re-segmentation over vanish / appear confirmation windows (c_meas of existence events)
    t2 = time.time()
    M = cfg["measure"]
    win = int(round(M["persistent_check_s"] * fps))
    recheck = {}
    budget = int(C["sam3"].get("max_rechecks", 24))
    for tr in tracks:
        if tr["prompt"] in TOOL_PROMPTS or budget <= 0:
            continue
        runs = present_runs(tr["area"] > 0)
        for k, (s, e) in enumerate(runs):
            nxt = runs[k + 1][0] if k + 1 < len(runs) else None
            if e < T and budget > 0:
                hi = nxt if (nxt is not None and nxt - e < win) else min(T, e + win)
                recheck[(tr["obj_id"], "vanish", e)] = models.sam.recheck(frames, tr["prompt"], tr["box"][e - 1], e, hi)
                budget -= 1
            if s > 0 and budget > 0:
                prev_end = runs[k - 1][1] if k > 0 else None
                lo = max(0, s - win) if prev_end is None else max(prev_end, s - win)
                recheck[(tr["obj_id"], "appear", s)] = models.sam.recheck(frames, tr["prompt"], tr["box"][s], lo, s)
                budget -= 1
    t_re = time.time() - t2

    # geometry: MoGe-3 at 4 fps + native fps within ±dense_window_s of fast-change candidates
    t3 = time.time()
    base = np.unique(np.round(np.arange(0, T / fps, 1.0 / C["moge"]["fps"]) * fps).astype(int))
    base = base[base < T]
    dense = _candidate_frames([t for t in tracks if t["prompt"] not in TOOL_PROMPTS], T, fps, C["moge"]["dense_window_s"])
    cap = int(C["moge"].get("max_dense_frames", 120))
    dense = sorted(dense - set(base.tolist()))[:cap]
    S_idx = np.array(sorted(set(base.tolist()) | set(dense)))
    gshape = (int(frames.shape[1] * GEO_SCALE), int(frames.shape[2] * GEO_SCALE))
    points, valid = [], []
    for t in S_idx:
        g = models.moge.infer(frames[t])
        points.append(_resize(g["points"].astype(np.float32), gshape, nearest=False).astype(np.float16))
        valid.append(_resize(g.get("mask", np.ones(g["points"].shape[:2], bool)).astype(bool), gshape).astype(bool))
    t_moge = time.time() - t3
    t4 = time.time()
    flows = [_resize(models.raft.flow(frames[S_idx[i]], frames[S_idx[i + 1]]).astype(np.float32), gshape,
                     nearest=False).astype(np.float16) for i in range(len(S_idx) - 1)]
    # flow vectors are in RAFT-grid pixels; rescale to the geometry grid
    fscale = GEO_SCALE / C["raft"]["scale"]
    flows = [(f.astype(np.float32) * fscale).astype(np.float16) for f in flows]
    t_raft = time.time() - t4
    for tr in tracks:                          # masks are kept at 1/4 resolution
        tr["masks"] = {int(t): m for t, m in tr["masks"].items()}
    return dict(prompts=prompts, tracks=tracks, n_raw_tracks=len(raw), id_switches=n_switch, recheck=recheck,
                score_source=sam.get("_meta", {}).get("score_source"), start_frames={k: v.get("start_frame", 0)
                for k, v in sam.items() if not k.startswith("_")},
                times=S_idx / fps, frame_idx=S_idx, dense_idx=np.array(dense, int), fps=fps, n_native=T,
                points=points, valid=valid, flows=flows, frame_shape=frames.shape[1:3], geo_shape=gshape,
                timing=dict(sam=t_sam, link=t_link, recheck=t_re, moge=t_moge, raft=t_raft, total=time.time() - t0))


def perceive_extra(row, P: dict, models: Models, cfg, extra_prompts: list[str]) -> dict:
    """12/11 (prereg §22): track EXTRA generic prompts (e.g. object, utensil, tool) on a video whose raw perception
    P already exists, and merge the new tracks into a copy of P. SAM + DINOv2 linking + crop re-checks run for the
    new prompts only; MoGe points, RAFT flows and the geometry frames are reused unchanged. New tracks are tagged
    extra=True so stage B audits them even though their prompt is generic; prompts already in P are skipped."""
    C = cfg["perception"]
    t0 = time.time()
    have = {tr["prompt"] for tr in P["tracks"]} | set(P["prompts"]["objects"]) | set(P["prompts"]["extra"])
    new = [q for q in extra_prompts if q not in have]
    Q = {k: v for k, v in P.items()}
    Q["tracks"] = list(P["tracks"])
    Q["recheck"] = dict(P.get("recheck", {}))
    Q["prompts"] = dict(P["prompts"], extra_generic=new)
    if not new:
        Q["timing_extra"] = dict(sam=0.0, total=0.0)
        return Q
    frames, times_all, fps, idx_all = read_frames(row["video_path"])
    T = len(frames)
    sam = models.sam.track(row["video_path"], new, T, fps, downsample=4, frames=frames)
    t_sam = time.time() - t0
    raw = to_tracks(sam, T, C["sam3"]["min_area_frac"])
    for tr in raw:                                            # keep ids apart from the original tracks
        tr["obj_id"] = f"x{tr['obj_id']}"
    crops, keys = endpoint_crops(frames, raw, 4)
    emb = dict(zip(keys, models.dino.embed(crops))) if crops else {}
    tracks = link_tracks(raw, fps, emb, max_gap_s=cfg["measure"]["persistent_check_s"])
    M = cfg["measure"]
    win = int(round(M["persistent_check_s"] * fps))
    budget = int(C["sam3"].get("max_rechecks", 24))
    for tr in tracks:
        tr["extra"] = True
        tr["masks"] = {int(t): m for t, m in tr["masks"].items()}
        runs = present_runs(tr["area"] > 0)
        for k, (s_, e) in enumerate(runs):
            if budget <= 0:
                break
            nxt = runs[k + 1][0] if k + 1 < len(runs) else None
            if e < T:
                hi = nxt if (nxt is not None and nxt - e < win) else min(T, e + win)
                Q["recheck"][(tr["obj_id"], "vanish", e)] = models.sam.recheck(frames, tr["prompt"], tr["box"][e - 1], e, hi)
                budget -= 1
            if s_ > 0 and budget > 0:
                prev_end = runs[k - 1][1] if k > 0 else None
                lo = max(0, s_ - win) if prev_end is None else max(prev_end, s_ - win)
                Q["recheck"][(tr["obj_id"], "appear", s_)] = models.sam.recheck(frames, tr["prompt"], tr["box"][s_], lo, s_)
                budget -= 1
        Q["prompts"]["material"].setdefault(tr["prompt"], "rigid")   # generic prompts: audited as rigid
    Q["tracks"] += tracks
    Q["n_raw_tracks"] = P.get("n_raw_tracks", 0) + len(raw)
    Q["timing_extra"] = dict(sam=t_sam, n_new_tracks=len(tracks), total=time.time() - t0)
    return Q


# ------------------------------------------------------------------ stage B helpers
def _propagate(yx, flows_from, shape):
    """Move geometry-grid pixel coordinates through a chain of flows on the same grid."""
    pts = yx.astype(float)
    for f in flows_from:
        fy = np.clip(pts[:, 0].astype(int), 0, f.shape[0] - 1)
        fx = np.clip(pts[:, 1].astype(int), 0, f.shape[1] - 1)
        d = f[fy, fx].astype(float)
        pts[:, 1] += d[:, 0]
        pts[:, 0] += d[:, 1]
    pts[:, 0] = np.clip(pts[:, 0], 0, shape[0] - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, shape[1] - 1)
    return pts.astype(int)


def surface_area_3d(points: np.ndarray, mask: np.ndarray) -> float:
    """3D area of a mask from a point map: sum of |∂P/∂x × ∂P/∂y| over the mask pixels."""
    P = points.astype(np.float32)
    dx = np.zeros_like(P)
    dy = np.zeros_like(P)
    dx[:, :-1] = P[:, 1:] - P[:, :-1]
    dy[:-1] = P[1:] - P[:-1]
    a = np.linalg.norm(np.cross(dx, dy), axis=-1)
    a[~np.isfinite(a)] = 0
    return float(a[mask].sum())


def _overlap(ma: dict, mb: dict) -> int:
    return int(sum((ma[t] & mb[t]).sum() for t in ma if t in mb and ma[t].shape == mb[t].shape))


def _legacy_tracks(P, cfg):
    tracks = to_tracks(P["sam"], P["n_native"], cfg["perception"]["sam3"]["min_area_frac"])
    return link_tracks(tracks, P["fps"], None, max_gap_s=cfg["measure"]["persistent_check_s"])


# v2 (12/08, prereg §14): the prompt asks for a pour / fill; used only to gate V6, never as a verdict
CAPTION_POUR = re.compile(r"\b(pour|pours|poured|pouring|fill|fills|filled|filling|refill|refills|refilled|refilling)\b")


def measure(row, P: dict, cfg) -> dict:
    """Stage B: build ObjSeries for audited objects."""
    M = cfg["measure"]
    rng = np.random.default_rng(M["seed"])
    fps, T = P["fps"], P["n_native"]
    import cv2
    tracks = P["tracks"] if "tracks" in P else _legacy_tracks(P, cfg)
    prompts = P["prompts"]
    G = tuple(P.get("geo_shape") or P["points"][0].shape[:2])
    S_idx = np.asarray(P["frame_idx"])
    ts = np.asarray(P["times"], float)
    recheck = P.get("recheck", {})
    use_cam = M.get("camera_correction", True)
    caption_pour = bool(CAPTION_POUR.search(str(row.get("caption", "") or "").lower()))

    # F6: collective / vague prompts (collection, pair, item ...) are not audited as single objects
    generic_excluded = sorted({tr["prompt"] for tr in tracks if tr["prompt"] in GENERIC})
    audited = [k for k, tr in enumerate(tracks) if tr.get("extra") or
               (tr["prompt"] not in TOOL_PROMPTS and tr["prompt"] not in GENERIC)]
    geo_on = str(M.get("existence_check", "v1")) == "v2geo"
    if geo_on:                                   # v2geo (prereg §20): caption words that are not objects
        from .measure.geo_check import NONOBJECT
        audited = [k for k in audited if tracks[k].get("extra") or tracks[k]["prompt"] not in NONOBJECT]
    by_prompt: dict = {}
    for k, tr in enumerate(tracks):
        by_prompt.setdefault(tr["prompt"], []).append(k)
    # M1 (12/07): material of caption nouns outside the lexicon from the reviewed noun table, not from the CLIP crop
    # decision stored at extraction (CLIP labelled sink, chicken, rim ... as liquid). Switch: measure.material_source
    mat_by_prompt = dict(prompts["material"])
    material_changes = {}
    if M.get("material_source", "noun_table") == "noun_table":
        from .data.noun_materials import load_table, resolve_materials
        cand = sorted({tr["prompt"] for tr in tracks} - set(TOOL_PROMPTS) - {STREAM_PROMPT})
        mat_by_prompt, material_changes = resolve_materials(prompts["material"], cand, NOUN2MAT,
                                                            load_table(M.get("noun_table", "docs/noun_materials.csv")))
    material = {k: mat_by_prompt.get(tracks[k]["prompt"], NOUN2MAT.get(tracks[k]["prompt"], "unknown"))
                for k in range(len(tracks))}

    def mask_at(k, t_native):
        m = tracks[k]["masks"].get(int(t_native))
        return None if m is None else _resize(m, G).astype(bool)

    union = []
    for t in S_idx:
        u = np.zeros(G, bool)
        for k in range(len(tracks)):
            m = mask_at(k, t)
            if m is not None:
                u |= m
        union.append(u)

    bg_ref = None
    if len(S_idx):
        ys, xs = np.nonzero(~union[0] & P["valid"][0])
        if len(ys) >= 50:
            kk = rng.choice(len(ys), size=min(400, len(ys)), replace=False)
            bg_ref = np.stack([ys[kk], xs[kk]], 1)
    bg_ok = np.zeros(len(S_idx), bool)
    rigid_diag = []
    edge_px = int(M.get("edge_exclude_px", 1))

    # F1: per-frame depth scale against frame 0 from background depth ratios (fallback when RANSAC fails)
    scale = None
    if use_cam and M.get("scale_fallback", True) and bg_ref is not None:
        scale = frame_scale_series(P["points"], P["valid"], union, bg_ref, _propagate, P["flows"],
                                   static_px=float(M.get("static_flow_px", 0.5)),
                                   mad_max=float(M.get("scale_mad_max", 0.05)),
                                   min_pts=int(M.get("scale_min_pts", 30)))
    n_fallback = n_edge_rigid = 0

    # F2: containers — duplicate tracks of one physical container are merged before liquids are assigned
    cont_ids = [j for j in range(len(tracks)) if tracks[j]["prompt"] in CONTAINERS]
    cont_rep = merge_duplicate_containers({j: tracks[j]["masks"] for j in cont_ids},
                                          float(M.get("container_merge_iou", 0.6))) if cont_ids else {}
    cont_groups: dict = {}
    for j, r in cont_rep.items():
        cont_groups.setdefault(r, []).append(j)
    cmerged = {r: union_masks({j: tracks[j]["masks"] for j in mem}, mem) for r, mem in cont_groups.items()}
    level_reasons = {r: 0 for r in LEVEL_REASONS}
    # per-frame reasons, record only (no effect on values): (object, native frame, reason) for failure views
    trace_rigid, trace_level = [], []
    n_gap_filled = n_level_rel_only = 0
    pending_rels: dict = {}

    # ---------------- per-object series
    objs, track_ok, occl_ratio, flicker = [], [], [], 0
    exist_reasons: dict = {}
    present_cnt = unknown_cnt = 0
    obj_of = {}
    occ_by = {}
    for k in audited:
        tr = tracks[k]
        mat = material[k]
        oname = f"{tr['prompt']}#{tr['obj_id']}"
        present_native = tr["area"] > 0
        others = [tracks[j]["masks"] for j in range(len(tracks)) if j != k]
        if geo_on and len(S_idx):                # v2geo (12/11): an overlap is an occlusion only if in front and moving
            from .measure.geo_check import occlusion_flags_3d
            occ, occ_tag = occlusion_flags_3d(tr["masks"], others, T, S_idx, P["points"], P["valid"], P["flows"],
                                              G, _resize, M)
            for tg in occ_tag:
                if tg:
                    exist_reasons[f"occ3d:{tg}"] = exist_reasons.get(f"occ3d:{tg}", 0) + 1
        else:
            occ = occlusion_flags(tr["masks"], others, T)
        occ_by[k] = occ
        occl_ratio.append(float(occ[~present_native].mean()) if (~present_native).any() else 0.0)
        # occlusion release: the first mask of a run overlapped another object's mask just before
        revealed = np.zeros(T, bool)
        for s, _ in present_runs(present_native):
            if s == 0:
                continue
            m0 = tr["masks"].get(s)
            for om in others:
                for tt in range(max(0, s - 3), s):
                    m = om.get(tt)
                    if m is not None and m0 is not None and m.shape == m0.shape and (m & m0).sum() > 0.3 * max(m0.sum(), 1):
                        revealed[s] = True
        # re-segmentation evidence: crop re-check scores (stage A) or same-name masks at the last location
        reseg = np.zeros(T, np.float32)
        for (oid, kind, t), sc in recheck.items():
            if oid == tr["obj_id"]:
                lo, hi = (t, min(T, t + int(M["persistent_check_s"] * fps))) if kind == "vanish" else \
                    (max(0, t - int(M["persistent_check_s"] * fps)), t)
                reseg[lo:hi] = np.maximum(reseg[lo:hi], sc)
        v1b = str(M.get("existence_check", "v1")) in ("v1b", "v2geo")   # v2geo keeps every v1b check
        if not recheck or v1b:                   # v1b: the same-name check runs for every object, not only without crops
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
                        reseg[t] = max(reseg[t], np.nan_to_num(tracks[j]["c_trk"][t]))
        if v1b:                                  # prereg §17: per-candidate check status, minimum run and window
            ck = {(kind, int(t)) for (oid, kind, t) in recheck if oid == tr["obj_id"]}
            mr = int(round(float(M.get("existence_min_run_s", 0.5)) * fps))
            mo = int(round(float(M.get("existence_min_obs_s", 0.5)) * fps))
            edge_fn = None
            if geo_on and len(S_idx):            # v2geo (12/11): the 2D edge band only holds if the flow leaves the frame
                from .measure.geo_check import leaving_by_flow

                def edge_fn(kind, t_, k=k):
                    m_ = tracks[k]["masks"].get(int(t_))
                    r_ = leaving_by_flow(None, m_, int(t_), S_idx, P["flows"], G, _resize, fps,
                                         M["persistent_check_s"], M)
                    if r_ is not None:
                        key = f"edge3d:{'leaving' if r_ else 'staying'}"
                        exist_reasons[key] = exist_reasons.get(key, 0) + 1
                    return r_
            trans = detect_transitions(present_native, fps, tr["box"], occ, reseg, M["edge_frac"],
                                       M["persistent_check_s"], M["min_gap_frames"], revealed=revealed,
                                       checked_keys=ck, min_run=mr, min_obs=mo, edge_fn=edge_fn)
        else:
            trans = detect_transitions(present_native, fps, tr["box"], occ, reseg, M["edge_frac"],
                                       M["persistent_check_s"], M["min_gap_frames"], revealed=revealed)
        if geo_on and len(S_idx):                # v2geo: MoGe depth + RAFT flow around each verified candidate
            from .measure.geo_check import geo_check

            def _own(tn, k=k):
                m = mask_at(k, tn)
                return m if m is not None and m.any() else None

            def _others(i, k=k):
                m = mask_at(k, S_idx[i])
                return union[i] & ~m if m is not None else union[i]
            trans, _ = geo_check(trans, fps, T, M["persistent_check_s"], _own, S_idx, P["points"], P["valid"],
                                 P["flows"], _others, G, M)
        for d_ in trans:
            exist_reasons[f"{d_.kind}:{d_.reason}"] = exist_reasons.get(f"{d_.kind}:{d_.reason}", 0) + 1
        runs = present_runs(present_native)
        flicker += sum(1 for k2 in range(1, len(runs)) if runs[k2][0] - runs[k2 - 1][1] < M["min_gap_frames"])
        disc = [Disc(d.kind, d.t_index / fps,
                     (d.gap_end / fps) if d.transient and d.gap_end else d.t_index / fps + M["persistent_check_s"],
                     d.verified, d.transient, d.c_meas, reason=d.reason) for d in trans]

        area = np.array([tr["area"][t] for t in S_idx], np.float32)
        present = area > 0
        c_trk = np.array([np.nan_to_num(tr["c_trk"][t]) for t in S_idx], np.float32)
        q = np.full(len(S_idx), np.nan, np.float32)
        q_nocam = np.full(len(S_idx), np.nan, np.float32)
        c_meas = np.zeros(len(S_idx), np.float32)
        series_mat = mat
        chan = None                                       # M4: per-sample level channel (contained liquid only)

        if mat == "rigid" and bg_ref is not None:
            first = int(np.argmax(present)) if present.any() else None
            if first is not None:
                m0 = mask_at(k, S_idx[first])
                ys, xs = np.nonzero(m0 & P["valid"][first])
                if len(ys) < 20:
                    trace_rigid += [(oname, int(S_idx[i]), "few_points_first") for i in range(len(S_idx)) if present[i]]
                if len(ys) >= 20:
                    kk = rng.choice(len(ys), size=min(200, len(ys)), replace=False)
                    obj_px = np.stack([ys[kk], xs[kk]], 1)
                    bg0 = _propagate(bg_ref, P["flows"][:first], G)
                    pts0 = P["points"][first].astype(float)
                    ref_bg3, ref_ob3 = pts0[bg0[:, 0], bg0[:, 1]], pts0[obj_px[:, 0], obj_px[:, 1]]
                    for i in range(first, len(S_idx)):
                        if not present[i]:
                            continue
                        if touches_border(tr["masks"].get(int(S_idx[i])), edge_px):
                            n_edge_rigid += 1                 # F3: object cut by the frame border -> Unknown
                            trace_rigid.append((oname, int(S_idx[i]),
                                                "edge:" + border_sides(tr["masks"].get(int(S_idx[i])), edge_px)))
                            continue
                        # partial occlusion: object points under a hand / object in front leave the visible mask
                        # (keep_o below) and are dropped; < 6 left -> few_points (Unknown). No area rule: a held
                        # or turning object loses area without being covered (pilot v3, P28 / ac3adc).
                        bgi = _propagate(bg0, P["flows"][first:i], G)
                        obi = _propagate(obj_px, P["flows"][first:i], G)
                        mi = mask_at(k, S_idx[i])
                        keep_o = mi[obi[:, 0], obi[:, 1]] if mi is not None else np.zeros(len(obi), bool)
                        keep_b = ~union[i][bgi[:, 0], bgi[:, 1]]
                        pts = P["points"][i].astype(float)
                        cur_bg = pts[bgi[keep_b, 0], bgi[keep_b, 1]]
                        cur_ob = pts[obi[keep_o, 0], obi[keep_o, 1]]
                        # ablation value: same object fit without the background depth-scale correction
                        nc = rigid_quantity(ref_bg3[keep_b], ref_bg3[keep_b], ref_ob3[keep_o], cur_ob,
                                            M["ransac_iters"], M["ransac_inlier_px"], rng=rng)
                        if nc["valid"]:
                            q_nocam[i] = nc["q"]
                        if not use_cam:
                            cur_bg = ref_bg3[keep_b]
                        res = rigid_quantity(ref_bg3[keep_b], cur_bg, ref_ob3[keep_o], cur_ob,
                                             M["ransac_iters"], M["ransac_inlier_px"], rng=rng)
                        c_fac = 1.0
                        why = "ok" if res["valid"] else ("bg_fail" if res["bg_inlier"] < 0.5 else "obj_fail")
                        if keep_o.sum() < 6:
                            why = "few_points"
                        if not res["valid"] and scale is not None and scale["ok"][i] and scale["ok"][first]:
                            # F1 fallback: background RANSAC failed (textureless background, too few flow
                            # correspondences) -> scale from the median background depth ratio
                            res = rigid_quantity(None, None, ref_ob3[keep_o], cur_ob, M["ransac_iters"],
                                                 M["ransac_inlier_px"], rng=rng,
                                                 s_bg_override=scale["s"][i] / scale["s"][first])
                            c_fac = 0.8
                            n_fallback += int(res["valid"])
                            why = "ok_fallback" if res["valid"] else why + "+fallback_fail"
                        bg_ok[i] |= res["valid"]
                        trace_rigid.append((oname, int(S_idx[i]), why))
                        if res["valid"]:
                            q[i] = res["q"]
                            c_meas[i] = c_fac * min(res["bg_inlier"], res["obj_inlier"])
                            rigid_diag.append((1 - res["obj_inlier"], res.get("obj_residual", np.nan)))
        elif mat == "liquid":
            # F2: containment-based assignment (LabPics-style) on merged container tracks
            cont, _ = assign_container(tr["masks"], cmerged, float(M.get("liquid_contain_min", 0.5)))
            stream_k = by_prompt.get(STREAM_PROMPT, [])
            if cont is None:
                series_mat = "liquid_surface"            # surface liquid: 3D area from the point map
                for i, t in enumerate(S_idx):
                    m = mask_at(k, t)
                    if m is not None and m.any():
                        if touches_border(tr["masks"].get(int(t)), edge_px):
                            continue                     # F3: area cut by the frame border
                        q[i] = surface_area_3d(P["points"][i], m & P["valid"][i])
                        c_meas[i] = float(P["valid"][i][m].mean())
            else:
                group = set(cont_groups[cont])
                # v3 rules (agreed 12/06, docs/MEASURE_FIX_PLAN.md): short container-track gaps filled from the
                # neighbouring frames; rim not visible -> Unknown; bottom cut -> direction from the rim-to-surface
                # distance; looking down into the container -> 3D surface area (sudden change only); objects
                # dropped into the liquid -> measured, with an 'insert' relation; no liquid mask -> Unknown
                gap_n = max(1, int(round(float(M.get("container_gap_s", 1.0)) * fps)))
                cnat, filled = fill_mask_gaps(cmerged[cont], [int(t) for t in S_idx], gap_n,
                                              float(M.get("container_gap_iou", 0.7)))
                n_gap_filled += len(filled)
                h_ok = [mask_aspect(m) for m in cmerged[cont].values() if m is not None and m.any()
                        and not touches_border(m, edge_px)]
                h_ref = float(np.median(h_ok)) if h_ok else np.nan
                h_min = float(M.get("container_height_min_ratio", 0.85))
                td_gap = float(M.get("topdown_gap", 0.2))
                others = [j for j in range(len(tracks)) if j != k and j not in group
                          and tracks[j]["prompt"] != STREAM_PROMPT and material.get(j) != "liquid"]
                front = [j for j in others if tracks[j]["prompt"] in TOOL_PROMPTS or tracks[j]["prompt"] in CONTAINERS]
                dropped_in = [j for j in others if j not in front]
                side, topv = {}, {}
                chan = np.full(len(S_idx), "", dtype=object)
                occ_depth = bool(M.get("occlusion_depth", False))
                occ_margin = float(M.get("occlusion_depth_margin", 0.02))
                obs_on = bool(M.get("observability", False))
                obs_view_min = float(M.get("obs_view_min_deg", 40))
                obs_shallow = float(M.get("obs_shallow_ratio", 0.35))
                obs_colfrac = float(M.get("obs_surface_colfrac", 0.4))
                obs_fill = float(M.get("obs_column_fill", 0.5))
                # 12/08 (exploratory): fill fraction by volume, slice-integrated along the container axis
                vol_on = str(M.get("level_proxy", "height")) == "volume"
                vol_tilt = float(M.get("volume_tilt_max_deg", 60))
                ins_flag = np.zeros(len(S_idx), bool)

                def why(i, t, r):
                    level_reasons[r.split(":")[0]] += 1
                    trace_level.append((oname, int(t), r))

                for i, t in enumerate(S_idx):
                    cn = cnat.get(int(t))
                    if cn is None or not cn.any():
                        why(i, t, "no_container")
                        continue
                    sides = border_sides(cn, edge_px)
                    if "T" in sides:
                        why(i, t, "edge:" + sides)               # rim not visible
                        continue
                    if "B" in sides and ("L" in sides or "R" in sides):
                        why(i, t, "edge:" + sides)               # bottom and width both cut
                        continue
                    if not sides and np.isfinite(h_ref) and mask_aspect(cn) < h_min * h_ref:
                        why(i, t, "truncated")                   # an end is hidden; cannot tell which
                        continue
                    cm, lm = _resize(cn, G).astype(bool), mask_at(k, t)
                    sm = None
                    for s_ in stream_k:
                        x = mask_at(s_, t)
                        sm = x if sm is None else (sm | x if x is not None else sm)
                    ys_c = np.nonzero(cm.any(1))[0]
                    if not len(ys_c):
                        why(i, t, "no_container")
                        continue
                    c_top, c_bot = int(ys_c.min()), int(ys_c.max())
                    Hc = c_bot - c_top + 1
                    inside = np.zeros_like(cm)
                    inside[c_top + max(1, Hc // 8):] = True
                    inside &= cm
                    lim = 0.02 * max(inside.sum(), 1)
                    fr = [j for j in front if mask_at(j, t) is not None and (mask_at(j, t) & inside).sum() > lim]
                    hands_late = []
                    if occ_depth:                                # M3: only real occluders in front of the container
                        pts_i, val_i = P["points"][i], P["valid"][i]
                        hands_late = [j for j in fr if tracks[j]["prompt"] == "hand"]
                        fr = [j for j in fr if tracks[j]["prompt"] != "hand"
                              and not is_support(tracks[j]["prompt"], mask_at(j, t) & cm, c_top, c_bot)
                              and in_front(mask_at(j, t), cm, pts_i, val_i, occ_margin)]
                        hands_late = [j for j in hands_late if in_front(mask_at(j, t), cm, pts_i, val_i, occ_margin)]
                    if fr:
                        why(i, t, "occluded:" + ",".join(tracks[j]["prompt"] for j in fr))
                        continue
                    ins = [j for j in dropped_in if mask_at(j, t) is not None and (mask_at(j, t) & inside).sum() > lim]
                    ins_flag[i] = bool(ins)
                    liq = (lm & box_fill(cm)) if lm is not None else None
                    if liq is None or not liq.any():
                        why(i, t, "liquid_missing")              # SAM found no liquid here: empty or missed
                        continue
                    l_bot = int(np.nonzero(liq.any(1))[0].max())
                    if (c_bot - l_bot) > td_gap * Hc:
                        # the liquid ends well above the container bottom: we see its surface from above (or
                        # through the opening), not the liquid column, so rows say nothing about the level
                        topv[i] = (surface_area_3d(P["points"][i], liq & P["valid"][i]),
                                   float(P["valid"][i][liq].mean()))
                        why(i, t, "topdown")
                        continue
                    if obs_on:                                   # M2: viewing direction from the point map
                        ang = view_axis_angle(cm, P["points"][i], P["valid"][i], c_top, c_bot)
                        if np.isfinite(ang) and ang < obs_view_min:
                            why(i, t, f"steep_view:{ang:.0f}")
                            continue
                    if not sides and solidity(cm) >= float(M.get("tilt_min_solidity", 0.92)):
                        g = container_geometry(cm)              # tilt only from an unoccluded, uncut mask
                        if g is not None and g["tilt_reliable"] and g["tilt"] > (vol_tilt if vol_on else M["tilt_max_deg"]):
                            why(i, t, "tilted")
                            continue
                    sr = liquid_surface_row(cm, lm, sm, c_top)
                    if sr is None:
                        why(i, t, "few_columns")
                        continue
                    row_s, colfrac = sr
                    wr = rim_width(cm, c_top, Hc)
                    if hands_late and any(surface_band_hit(mask_at(j, t), cm, row_s, max(1, Hc // 20), lim)
                                          for j in hands_late):
                        why(i, t, "occluded:hand@surface")       # M3: the hand covers the surface line
                        continue
                    if obs_on:                                   # M2: observability of the level itself
                        if np.isfinite(wr) and wr > 0 and Hc / wr < obs_shallow:
                            why(i, t, f"shallow:{Hc / wr:.2f}")
                            continue
                        if colfrac < obs_colfrac:
                            why(i, t, f"short_surface:{colfrac:.2f}")
                            continue
                        if column_fill(liq, cm, row_s, c_bot) < obs_fill:
                            why(i, t, "no_column")
                            continue
                    if vol_on:                                   # volume fraction needs the whole container
                        if "B" in sides:
                            why(i, t, "bottom_cut")
                            continue
                        shape = row_hull(cm | (liq if liq is not None else np.zeros_like(cm)))
                        vf = volume_fraction(shape, lm, sm, c_top)
                        if not vf["valid"]:
                            why(i, t, "vol_fail:" + vf["reason"])
                            continue
                        side[i] = ("abs", vf["q"], colfrac, Hc / wr if np.isfinite(wr) and wr > 0 else np.nan)
                        why(i, t, "vol" + (":" + sides if sides else "") + f":{vf['q']:.2f}")
                        continue
                    if "B" in sides:                             # bottom cut: rim-to-surface distance / rim width
                        if not np.isfinite(wr) or wr < 3:
                            why(i, t, "few_columns")
                            continue
                        side[i] = ("rel", (row_s - c_top) / wr, colfrac)
                        why(i, t, "rel:" + sides)
                    else:                                        # rim and bottom visible (a side cut keeps H)
                        side[i] = ("abs", float(np.clip((c_bot - row_s) / Hc, 0, 1)), colfrac,
                                   Hc / wr if np.isfinite(wr) and wr > 0 else np.nan)
                        why(i, t, "ok" + (":" + sides if sides else "") + f":{side[i][1]:.2f}")
                if len(topv) > len(side):
                    series_mat = "liquid_surface"                # mostly seen from above: 3D surface area
                    for i, (a3, c) in topv.items():
                        q[i], c_meas[i] = a3, c
                        chan[i] = "area"
                    level_reasons["other_view"] += len(side)
                else:
                    level_reasons["other_view"] += len(topv)
                    asp = [v[3] for v in side.values() if v[0] == "abs" and np.isfinite(v[3])]
                    a_ref = float(np.median(asp)) if asp else np.nan
                    rels = [v[1] for v in side.values() if v[0] == "rel"]
                    if rels and not np.isfinite(a_ref):          # never fully visible: scale unknown, direction kept
                        a_ref, c_rel = max(1.0, float(np.nanmax(rels)) * 1.05), 0.6
                        n_level_rel_only += 1
                    else:
                        c_rel = 0.8
                    for i, v in side.items():
                        chan[i] = v[0]
                        if v[0] == "abs":
                            q[i], c_meas[i] = v[1], v[2]
                        else:
                            q[i], c_meas[i] = 1.0 - v[1] / a_ref, c_rel * v[2]
                # objects dropped into the liquid (ice, a spoon): the level may rise or fall while they are in
                spans, on = [], None
                for i, f_ in enumerate(ins_flag):
                    if f_ and on is None:
                        on = i
                    if (not f_ or i == len(ins_flag) - 1) and on is not None:
                        e = i if f_ else i - 1
                        spans.append((float(ts[on]), float(ts[e]) + 1.0 / max(fps, 1e-6)))
                        on = None
                pending_rels[k] = [Rel("insert", 0, a_, b_, 1.0) for a_, b_ in spans]
        else:
            c_meas = present.astype(np.float32)             # existence-only materials

        present_cnt += int(present.sum())
        if series_mat in ("rigid", "liquid"):
            unknown_cnt += int((present & ~np.isfinite(q)).sum())
        track_ok.append(float(present_native.mean()))
        o = ObjSeries(row["video_id"], f"{tr['prompt']}#{tr['obj_id']}", series_mat, ts, q, area, present,
                      c_trk, c_meas, disc, alt={"nocam": q_nocam} if series_mat == "rigid" else {},
                      chan=chan if (chan is not None and M.get("level_channel_split", True)) else None)
        o.rels += pending_rels.pop(k, [])
        o.ctx = {"caption_pour": caption_pour}           # v2 (12/08): the prompt asks for pouring / filling
        objs.append(o)
        obj_of[k] = o

    # ---------------- F1: common-mode size change across rigid objects = camera / depth error -> Unknown
    rig = [o for o in objs if o.material == "rigid"]
    cm_frames = np.zeros(len(S_idx), bool)
    if len(rig) >= int(M.get("common_mode_min_objs", 2)):
        with np.errstate(divide="ignore", invalid="ignore"):
            log_a = np.stack([np.log(o.q.astype(float)) / 3.0 for o in rig])
        cm_frames = common_mode_frames(log_a, float(M.get("common_mode_dev", 0.10)),
                                       float(M.get("common_mode_spread", 0.05)),
                                       int(M.get("common_mode_min_objs", 2)))
        for o in rig:
            trace_rigid += [(o.obj, int(S_idx[i]), "common_mode") for i in np.nonzero(cm_frames & np.isfinite(o.q))[0]]
            o.q[cm_frames] = np.nan
            o.c_meas[cm_frames] = 0.0
    if any(o.material in ("rigid", "liquid") for o in objs):    # Unknown count after the common-mode check
        unknown_cnt = sum(int((o.present & ~np.isfinite(o.q)).sum()) for o in objs if o.material in ("rigid", "liquid"))

    # ---------------- counts N_k(t) per name, U^N and count transitions not explained by single tracks
    count_series = {}
    for name in {tracks[k]["prompt"] for k in audited}:
        ks = [k for k in audited if tracks[k]["prompt"] == name]
        N = np.sum([tracks[k]["area"] > 0 for k in ks], axis=0)
        UN = ~np.any([occ_by[k] for k in ks], axis=0)
        count_series[name] = (N, UN)
        rep = obj_of[ks[0]]
        single = [d.t for k in ks for d in obj_of[k].disc]
        for t in range(1, T):
            if N[t] != N[t - 1] and UN[t] and UN[t - 1]:
                tt = t / fps
                if any(abs(tt - s_) <= 2 / fps for s_ in single):
                    continue                              # already an individual appear / vanish
                lo, hi = max(0, t - int(0.5 * fps)), min(T, t + int(0.5 * fps))
                if np.all(N[lo:t] == N[t - 1]) and np.all(N[t:hi] == N[t]):  # stable on both sides
                    rep.disc.append(Disc("count_up" if N[t] > N[t - 1] else "count_down", tt, hi / fps, True,
                                         False, float(np.mean(UN[lo:hi]))))

    # ---------------- interactions (evidence separate from outcome, plan §4.2)
    inter_diag: dict = {}
    rel_log, cut_ref = interactions(row, tracks, prompts, objs, audited, obj_of, P, cfg, T, fps, count_series,
                                    cmerged=cmerged, info=inter_diag)

    H, W = P["frame_shape"]
    boxes = [tracks[k]["box"] for k in audited]
    pvb = dict(boxes_px=[np.c_[b[:, 0] * W, b[:, 1] * H, (b[:, 0] + b[:, 2]) * W, (b[:, 1] + b[:, 3]) * H] for b in boxes],
               areas_px=np.array([tracks[k]["area"] * H * W for k in audited]).reshape(len(audited), T),
               frame_area=float(H * W), id_switches=int(P.get("id_switches", 0)))
    rd = np.array(rigid_diag) if rigid_diag else np.zeros((0, 2))
    stats = dict(track_success=float(np.mean([s > 0.5 for s in track_ok])) if track_ok else 0.0,
                 occlusion_ratio=float(np.mean(occl_ratio)) if occl_ratio else 0.0,
                 flicker_segments=float(flicker), exist_reasons=exist_reasons,
                 unknown_ratio=float(unknown_cnt / max(present_cnt, 1)) if objs else 1.0,
                 bg_fail_ratio=float(1 - bg_ok.mean()) if len(bg_ok) else 1.0,
                 rigid_reject_ratio=float(np.nanmean(rd[:, 0])) if len(rd) else np.nan,
                 rigid_residual=float(np.nanmedian(rd[:, 1])) if len(rd) else np.nan,
                 id_switches=int(P.get("id_switches", 0)), score_source=P.get("score_source"),
                 common_mode_ratio=float(cm_frames.mean()) if len(cm_frames) else 0.0,
                 scale_fallback_used=int(n_fallback), edge_excluded_rigid=int(n_edge_rigid),
                 level_reasons=dict(level_reasons), containers_merged=int(len(cont_rep) - len(cont_groups)),
                 pour_miss=inter_diag.get("pour_miss"), generic_excluded=generic_excluded,
                 caption_noun_coverage=_noun_coverage(prompts, tracks),
                 container_gap_filled=int(n_gap_filled), level_rel_only=int(n_level_rel_only),
                 trace=dict(rigid=trace_rigid, level=trace_level),
                 material_changes={p: list(v) for p, v in material_changes.items()})
    return dict(objs=objs, stats=stats, duration=float(T / fps), relations=rel_log, cut_v6_reference=cut_ref,
                counts={k: (v[0].astype(np.int16), v[1]) for k, v in count_series.items()},
                pvb=pvb, timing=P.get("timing", {}))


# ------------------------------------------------------------------ interactions
def interactions(row, tracks, prompts, objs, audited, obj_of, P, cfg, T, fps, count_series, cmerged=None,
                 info: dict | None = None):
    """Detect pour / wipe / cut on the tracker mask grid, attach role-signed relations to the audited series.
    Returns (relation log, cut-V6 reference records)."""
    I = cfg["interaction"]
    by_prompt: dict = {}
    for k, tr in enumerate(tracks):
        by_prompt.setdefault(tr["prompt"], []).append(k)
    mask_shape = next((m.shape for tr in tracks for m in tr["masks"].values()), None)
    if mask_shape is None:
        return [], []
    diag = float(np.hypot(*mask_shape))
    G = tuple(P.get("geo_shape") or P["points"][0].shape[:2])
    fscale = mask_shape[0] / G[0]                              # flow (geometry grid) -> mask grid
    S_idx = np.asarray(P["frame_idx"])
    flows = {int(S_idx[i]): (f.astype(np.float32)) for i, f in enumerate(P.get("flows", []))}
    import cv2
    depth = {int(S_idx[i]): cv2.resize(p[..., 2].astype(np.float32), (mask_shape[1], mask_shape[0]),
                                        interpolation=cv2.INTER_NEAREST) for i, p in enumerate(P.get("points", []))}
    log, cut_ref = [], []
    # one entry per physical container (duplicate tracks merged, fix F2), so a container is never paired with
    # its own duplicate as source and sink
    containers = cmerged if cmerged is not None else \
        {k: tracks[k]["masks"] for k, tr in enumerate(tracks) if tr["prompt"] in CONTAINERS}
    taps = {k: tracks[k]["masks"] for k, tr in enumerate(tracks) if tr["prompt"] in TAPS}
    stream_ids = by_prompt.get(STREAM_PROMPT, [])
    stream, sprob = None, None
    if stream_ids:
        stream, sprob = {}, np.full(T, np.nan)
        for s in stream_ids:
            for t, m in tracks[s]["masks"].items():
                stream[t] = m if t not in stream else (stream[t] | m)
            sprob = np.fmax(sprob, tracks[s]["c_trk"][:T])
    liquids = [k for k in audited if obj_of[k].material.startswith("liquid")]
    holder = {}
    for k in liquids:                                          # same containment rule as the level (F2)
        c, _ = assign_container(tracks[k]["masks"], containers, float(cfg["measure"].get("liquid_contain_min", 0.5)))
        if c is not None:
            holder[k] = c

    # pour
    contents: dict = {}
    for k, c in holder.items():                              # liquid held by each container (F5)
        for t, mk in tracks[k]["masks"].items():
            d = contents.setdefault(c, {})
            d[t] = mk.copy() if t not in d else (d[t] | mk if d[t].shape == mk.shape else d[t])
    rels = []
    if containers and (stream is not None or flows):
        rels = detect_pour(stream, containers, T, fps, taps=taps, stream_prob=sprob,
                           flows=flows if stream is None else None, flow_scale=fscale, tilt_min=I["tilt_min_deg"],
                           min_s=I["pour_min_stream_s"], gap_s=I["gap_s"], flow_only_c=I["flow_only_c"],
                           contents=contents, touch_frac=float(I.get("touch_frac", 0.01)),
                           tilt_unknown_c=float(I.get("tilt_unknown_c", 0.5)))
    if info is not None:
        info["pour_miss"] = _pour_miss_reason(row, rels, containers, stream, contents)
    for r in rels:                                   # attach pour relations whether or not info is collected
        src_liq = [k for k, c in holder.items() if r.src is not None and c == r.src]
        dst_liq = [k for k, c in holder.items() if c == r.dst]
        src_ok = any(np.isfinite(obj_of[k].q[(obj_of[k].t >= r.t_s) & (obj_of[k].t <= r.t_e)]).mean() > 0.5
                     for k in src_liq) if src_liq else False
        log.append(dict(kind="pour", src=None if r.src is None else tracks[r.src]["prompt"],
                        dst=tracks[r.dst]["prompt"], t_s=r.t_s, t_e=r.t_e, c=r.c, evidence=r.evidence,
                        checkable="source+sink" if src_ok else "sink only"))
        for k in dst_liq:
            obj_of[k].rels.append(Rel("pour", +1, r.t_s, r.t_e, r.c))
        for k in src_liq:
            obj_of[k].rels.append(Rel("pour", -1, r.t_s, r.t_e, r.c))
        # the receiving container itself (rigid size series) gets no pour relation: its size must not change
        # while liquid is poured in (review 2026-12-06, bug 1; it made the container Unknown during pours)

    # wipe: tool on a liquid; c = min(tool mask score, contact-frame fraction); spatial coupling for surface
    # liquid: the wiped (swept) part gets the relation, the unswept remainder is a separate series without it
    swept_of = {}                                    # liquid track -> union of regions swept by any tool
    for tool in ("sponge", "cloth", "rag", "towel", "hand"):
        for s in by_prompt.get(tool, []):
            for k in list(liquids):
                rels = detect_wipe(tracks[s]["masks"], tracks[k]["masks"], T, fps, depth=depth,
                                   depth_rel=I["wipe_depth_rel"], motion_min=I["tool_motion_min"], diag=diag,
                                   min_s=I["pour_min_stream_s"], gap_s=I["gap_s"], dst=k)
                for r in rels:
                    a, b = int(r.t_s * fps), int(r.t_e * fps)
                    tool_score = float(np.nanmedian(tracks[s]["c_trk"][a:b])) if b > a else 0.0
                    c = min(r.c, tool_score)
                    o = obj_of[k]
                    log.append(dict(kind="wipe", src=tool, dst=tracks[k]["prompt"], t_s=r.t_s, t_e=r.t_e, c=c))
                    if o.material == "liquid_surface":
                        for t in range(a, min(b + 1, T)):
                            m = tracks[s]["masks"].get(t)
                            if m is not None:
                                swept_of[k] = m.copy() if swept_of.get(k) is None else (swept_of[k] | m)
                    o.rels.append(Rel("wipe", -1, r.t_s, r.t_e, c))
    for k, swept in swept_of.items():                # one unswept remainder per liquid (review bug 5: was one per wipe)
        rest = _split_surface(obj_of[k], tracks[k], swept, P, fps)
        if rest is not None:
            objs.append(rest)

    # cut: knife through a rigid / deformable object; c = min(knife mask score, passing-frame fraction)
    for s in by_prompt.get("knife", []):
        for k in audited:
            if obj_of[k].material not in ("rigid", "deformable") or tracks[k]["prompt"] == "knife":
                continue
            rels = detect_cut(tracks[s]["masks"], tracks[k]["masks"], T, fps, flows=flows, flow_scale=fscale,
                              min_s=I["cut_min_s"], gap_s=I["gap_s"], dst=k)
            for r in rels:
                a, b = int(r.t_s * fps), int(r.t_e * fps)
                c = min(r.c, float(np.nanmedian(tracks[s]["c_trk"][a:b])) if b > a else 0.0)
                obj_of[k].rels.append(Rel("cut", 0, r.t_s, r.t_e, c))
                for d in obj_of[k].disc:                 # count increase during a cut is explained
                    if d.kind in ("count_up", "appear") and r.t_s - 0.25 <= d.t <= r.t_e + 1.0:
                        d.explained = True
                log.append(dict(kind="cut", src="knife", dst=tracks[k]["prompt"], t_s=r.t_s, t_e=r.t_e, c=c))
                # reference analysis only (plan §4.3): cut but the piece count did not increase
                N, UN = count_series.get(tracks[k]["prompt"], (None, None))
                if N is not None:
                    pre = N[max(0, a - int(fps)):max(a, 1)]
                    post = N[min(T - 1, b):min(T, b + int(fps))]
                    if len(pre) and len(post) and UN[a:min(T, b + int(fps))].all():
                        cut_ref.append(dict(obj=tracks[k]["prompt"], t_s=r.t_s, t_e=r.t_e, c=c,
                                            n_before=int(np.median(pre)), n_after=int(np.median(post)),
                                            mismatch=bool(np.median(post) <= np.median(pre))))

    # contexts outside pour / wipe / cut make the involved objects Unknown (plan §4.2)
    cap = (row.get("caption") if hasattr(row, "get") else row["caption"]) or ""
    cap = cap.lower()
    span = (0.0, T / fps)
    # the caption says liquid is poured but no pour relation was found (source vessel or stream not tracked):
    # gradual changes of every liquid are admissible, only sudden ones remain candidates (agreed 12/06)
    if POUR_RE.search(cap) and not any(r.kind == "pour" for o in objs for r in o.rels):
        for k in audited:
            if obj_of[k].material.startswith("liquid"):
                obj_of[k].rels.append(Rel("pour_ctx", 0, span[0], span[1], 1.0))
    # ice may melt slowly within a few seconds: a gradual decrease is admissible, growth or a jump is not
    if not HEAT_RE.search(cap):
        for k in audited:
            if tracks[k]["prompt"] in ("ice cube", "ice", "ice cubes") and obj_of[k].material == "rigid":
                obj_of[k].rels.append(Rel("melt", -1, span[0], span[1], 1.0))
    for k in audited:
        o, name = obj_of[k], tracks[k]["prompt"]
        if HEAT_RE.search(cap) and \
                (o.material.startswith("liquid") or name in ("ice cube", "ice")):
            o.unknown_context.append(span)
        if EAT_RE.search(cap) and (name in FOODS or o.material.startswith("liquid")):
            o.unknown_context.append(span)
        if MIX_RE.search(cap) and o.material.startswith("liquid"):
            o.unknown_context.append(span)
    return log, cut_ref


def _noun_coverage(prompts: dict, tracks: list) -> float:
    """F7: fraction of the audited caption nouns that got at least one track (missed main objects are a
    perception limit that re-measurement cannot fix; reported as coverage)."""
    nouns = [n for n in prompts.get("objects", []) if n not in GENERIC and n not in TOOL_PROMPTS]
    if not nouns:
        return float("nan")
    seen = {tr["prompt"] for tr in tracks if np.asarray(tr["area"]).max(initial=0) > 0}
    return float(np.mean([n in seen for n in nouns]))


# caption context words, matched as whole words (calibration review 12/06). Plain substrings caught "filled"
# (a glass filled with water: static liquid) and "creating / features / beneath / meat" for "eat", so most train
# captions made their liquids pour_ctx or Unknown. The lists are built from word meaning (dictionary), not from the
# data and never from the expert explanations (labels): verbs with their regular / irregular forms.
_DOUBLE = {"drip", "stir", "sip", "dip", "drop", "slop"}


def _forms(*bases, irregular=()):
    out = set(irregular)
    for b in bases:
        out.add(b)
        if re.search(r"(s|sh|ch|x|z)$", b):
            out.add(b + "es")
        elif re.search(r"[^aeiou]y$", b):
            out.add(b[:-1] + "ies")
        else:
            out.add(b + "s")
        if b in _DOUBLE:
            out |= {b + b[-1] + "ed", b + b[-1] + "ing"}
        elif b.endswith("e"):
            out |= {b + "d", b[:-1] + "ing"}
        elif re.search(r"[^aeiou]y$", b):
            out |= {b[:-1] + "ied", b + "ing"}
        else:
            out |= {b + "ed", b + "ing"}
    return out


def _words(forms):
    return re.compile(r"\b(?:" + "|".join(sorted(forms, key=len, reverse=True)) + r")\b")


# liquid moving from one place to another (normal transfer; judged with the pouring-video θ). Static "filled" and
# the adjective "empty" are not actions; "being / gets filled" is.
POUR_FORMS = (_forms("pour", "refill", "decant", "drip", "dribble", "trickle", "spill", "flow", "stream", "splash",
                     "squirt", "spray", "gush", "cascade", "leak", "overflow", "drain", "siphon", "ladle", "dispense",
                     "drizzle", "squeeze", "spout", "slop", irregular=("spilt",))
              | {"fill", "fills", "filling", "empties", "emptied", "emptying", r"(?:being|gets|getting|got)\s+filled",
                 r"top(?:s|ped|ping)?\s+up"})
# heating / phase change: the amount of a liquid (or ice) changes by physics the engine does not model -> Unknown
HEAT_FORMS = _forms("melt", "dissolve", "boil", "simmer", "heat", "preheat", "thaw", "freeze", "evaporate", "sizzle",
                    irregular=("froze", "fry", "fried", "frying", "evaporation"))
# ("condense / condensation" left out: droplets on a cold glass do not change the amount inside)
# eating / drinking: food or liquid is consumed -> Unknown
EAT_FORMS = (_forms("eat", "bite", "chew", "drink", "sip", "swallow", "gulp", "slurp", "lick", "taste", "nibble",
                    "munch", "devour", "feed", "suck", irregular=("ate", "eaten", "bitten", "drank", "fed"))
             - {"drink", "drinks"})
# left out: "bit" (a bit of water), "drink / drinks" (mostly the noun: "pours a drink", 17 train captions also had a
# pouring word), "consume" (flames consuming); caption check of 12/06 (captions are model input, not labels)
# mixing / agitating a liquid: the surface and level are not stable -> Unknown
MIX_FORMS = (_forms("mix", "stir", "whisk", "blend", "shake", "swirl", "churn", "froth", "foam", "agitate", "slosh",
                    "emulsify", irregular=("shook", "shaken"))
             | {"mixer", "mixers", "blender", "blenders"})
MIX_FORMS -= {"foam", "foams"}                       # nouns ("a foam cup"); foaming / foamed stay
# caption examples (12/06, train captions): idioms and object nouns that are not liquid motion
POUR_FORMS = (POUR_FORMS - {"splash", "ladle", "ladles"}) | {r"splash(?!\s+of\s+colou?r)"}   # "a splash of color"
MIX_FORMS = (MIX_FORMS - {"mix"}) | {r"mix(?!\s+of\b)"}                                    # "a mix of hues"
POUR_RE, HEAT_RE, EAT_RE, MIX_RE = (_words(f) for f in (POUR_FORMS, HEAT_FORMS, EAT_FORMS, MIX_FORMS))
POUR_WORDS = POUR_RE                                  # kept name


def _pour_miss_reason(row, rels, containers, stream, contents):
    """Why a caption that mentions pouring produced no pour relation (None when not applicable)."""
    cap = ((row.get("caption") if hasattr(row, "get") else row["caption"]) or "").lower()
    if not POUR_RE.search(cap) or any(r.kind == "pour" for r in rels):
        return None
    if len(containers) < 2:
        return "containers_lt2"
    if stream is None:
        return "no_stream_track"
    from .measure.interaction import touch
    best = 0
    for t, sm in stream.items():
        n = sum(1 for k, d in containers.items()
                if touch(sm, d.get(t), 3) or touch(sm, contents.get(k, {}).get(t), 3))
        best = max(best, n)
    return "stream_touches_lt2" if best < 2 else "tilt_or_short"


def _split_surface(o: ObjSeries, tr: dict, swept_mask: np.ndarray, P: dict, fps: float):
    """Surface liquid outside the wiped region as its own series (no wipe relation applies to it)."""
    G = tuple(P.get("geo_shape") or P["points"][0].shape[:2])
    S_idx = np.asarray(P["frame_idx"])
    sw = _resize(swept_mask, G).astype(bool)
    q = np.full(len(S_idx), np.nan, np.float32)
    for i, t in enumerate(S_idx):
        m = tr["masks"].get(int(t))
        if m is None:
            continue
        mm = _resize(m, G).astype(bool) & ~sw & P["valid"][i]
        q[i] = surface_area_3d(P["points"][i], mm)
    if not np.isfinite(q).any():
        return None
    return ObjSeries(o.video_id, o.obj + "@unswept", "liquid_surface", o.t, q, o.area, o.present, o.c_trk,
                     o.c_meas, [], [], list(o.unknown_context))


def save(out: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(out, f)


def load(path: Path) -> dict:
    path = Path(path)
    if path.suffix == ".gz":
        import gzip
        with gzip.open(path, "rb") as f:
            return pickle.load(f)
    with open(path, "rb") as f:
        return pickle.load(f)


def save_raw(P: dict, path: Path, compress: bool = True):
    """Raw perception output for stage-B re-measurement. gzip level 1: masks (bool) shrink a lot, the
    float16 point maps and flows less; written to a temp name and renamed so a crash leaves no half file."""
    import gzip
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    final = path.with_suffix(".pkl.gz") if compress else path
    tmp = final.with_name(final.name + ".tmp")
    opener = (lambda q: gzip.open(q, "wb", compresslevel=1)) if compress else (lambda q: open(q, "wb"))
    with opener(tmp) as f:
        pickle.dump(P, f, protocol=5)
    tmp.replace(final)
    return final
