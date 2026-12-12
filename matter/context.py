"""Pilot (12/12, plan v3 §2): candidates = every visibility change of a judged track; context evidence C(c) over a
retrospective window [t - W_b, t + W_a] from the raw perception cache only (SAM masks/boxes, MoGe depth, re-segmentation
scores, link scores). No DINO embeddings are stored in raw, so identity context here is: same-noun tracks elsewhere,
same-noun overlap at the last location, re-link flags (link_score < 1) and re-segmentation. Patch similarity needs GPU
(P1) and is NOT computed here.

All geometry is at the mask resolution of raw (1/4 native). Times are native frames; windows in seconds via fps.
"""
from __future__ import annotations
import numpy as np

from .measure.existence import present_runs
from .perception.prompts import GENERIC, CONTAINERS, TAPS

EXPLAINERS = {"hand", "faucet", "stream of liquid", "tap", "spout", "dripper"}      # never judged, only context
HAND = {"hand"}
STREAM = {"stream of liquid"}

FEATURES = [
    # spatial
    "ov_at", "ov_hand_at", "ov_trend_pre", "ov_post_mean", "free_post", "border_dist", "outward_motion",
    "occ3d_front", "occ3d_depth_diff", "occluder_approach", "depth_missing", "occluder_missing",
    "flow_out_pre", "rel_flow_occ",                                   # RAFT (12/12 v3.1)
    # temporal
    "speed_pre", "run_len_pre", "gap_len", "returns_post", "t_return", "reseg_max", "reseg_missing",
    "flow_mag_pre", "cam_flow", "flow_missing",                        # RAFT
    # relational
    "hand_ov_pre", "hand_ov_post", "comotion", "inside_hand_pre", "hand_leaves_post", "container_pre",
    "container_vis_post", "stream_present", "hand_missing",
    # identity
    "same_noun_start_post", "same_noun_start_dist", "same_noun_overlap_gap", "relinked_near", "n_same_noun_alive",
    "area_ref", "size_ratio_first",
]
GROUPS = {
    "spatial": FEATURES[:14], "temporal": FEATURES[14:24], "relational": FEATURES[24:33], "identity": FEATURES[33:],
}
MISSING_BITS = ["depth_missing", "occluder_missing", "reseg_missing", "hand_missing", "flow_missing"]


def _iou_cover(a, b):
    """fraction of a covered by b."""
    if a is None or b is None or a.shape != b.shape:
        return 0.0
    s = a.sum()
    return float((a & b).sum() / s) if s else 0.0


def _centre(box):
    return np.array([box[0] + box[2] / 2, box[1] + box[3] / 2], float)


def _border_dist(box):
    x, y, w, h = box
    return float(max(0.0, min(x, y, 1 - x - w, 1 - y - h)))


def judged(tr) -> bool:
    p = tr["prompt"]
    if tr.get("extra"):
        return True
    return p not in EXPLAINERS and p not in GENERIC and p not in TAPS


def _slope(y):
    y = np.asarray(y, float)
    if len(y) < 3 or not np.isfinite(y).all():
        return 0.0
    x = np.arange(len(y), dtype=float)
    return float(np.polyfit(x, y, 1)[0] * len(y))     # change over the window


def _union_at(tracks, idx, t, shape):
    u = np.zeros(shape, bool)
    for j in idx:
        m = tracks[j]["masks"].get(t)
        if m is not None and m.shape == shape:
            u |= m
    return u


def candidates_and_context(P: dict, cfg: dict, W_b: float = 1.0, W_a: float = 1.0, init_s: float = 0.25,
                           a_min: float | None = None) -> list[dict]:
    """Returns one dict per candidate: video-agnostic fields (track, kind D/A/R, t, t_c, features...)."""
    M = cfg["measure"]
    fps, T = float(P["fps"]), int(P["n_native"])
    tracks = P["tracks"]
    a_min = M.get("min_object_area", 0.001) if a_min is None else a_min
    wb, wa, init = int(round(W_b * fps)), int(round(W_a * fps)), int(round(init_s * fps))
    shape = next((m.shape for tr in tracks for m in tr["masks"].values()), None)
    if shape is None:
        return []
    S_idx = np.asarray(P.get("frame_idx", []))
    points, valid = P.get("points"), P.get("valid")
    G = tuple(P.get("geo_shape") or (points[0].shape[:2] if points is not None and len(points) else shape))
    recheck = P.get("recheck", {}) or {}
    vis = [(tr["area"] >= a_min) for tr in tracks]
    hand_idx = [j for j, tr in enumerate(tracks) if tr["prompt"] in HAND]
    stream_idx = [j for j, tr in enumerate(tracks) if tr["prompt"] in STREAM]
    cont_idx = [j for j, tr in enumerate(tracks) if tr["prompt"] in CONTAINERS]
    by_prompt: dict = {}
    for j, tr in enumerate(tracks):
        by_prompt.setdefault(tr["prompt"], []).append(j)

    flows = P.get("flows")
    scale = (G[0] / shape[0], G[1] / shape[1])

    def flow_at(t):
        """RAFT flow (geo grid, px per geometry step) for the step whose start geometry frame is nearest <= t,
        with dt = native frames spanned by that step (audit I-01: steps are 1..7 frames, so every flow feature is
        divided by dt and multiplied by fps -> normalised width per second)."""
        if flows is None or len(S_idx) < 2:
            return None, None, 1
        i = int(np.searchsorted(S_idx, t, side="right") - 1)
        i = min(max(i, 0), len(flows) - 1)
        if abs(int(S_idx[i]) - t) > int(M.get("geo_max_gap", 6)):
            return None, None, 1
        return np.asarray(flows[i], np.float32), i, max(int(S_idx[i + 1]) - int(S_idx[i]), 1)

    def mask_geo(mask):
        import cv2
        return cv2.resize(mask.astype(np.uint8), (G[1], G[0]), interpolation=cv2.INTER_NEAREST).astype(bool)

    def geo_depth(t, mask):
        """median MoGe depth under mask at the nearest geometry frame (None if none within max_gap)."""
        if points is None or len(S_idx) == 0:
            return None
        i = int(np.argmin(np.abs(S_idx - t)))
        if abs(int(S_idx[i]) - t) > int(M.get("geo_max_gap", 6)):
            return None
        import cv2
        m = cv2.resize(mask.astype(np.uint8), (G[1], G[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
        v = valid[i] & m
        if v.sum() < 10:
            return None
        return float(np.median(np.asarray(points[i], np.float32)[..., 2][v]))

    out = []
    for k, tr in enumerate(tracks):
        if not judged(tr):
            continue
        v = vis[k]
        runs = present_runs(v)
        others_all = [j for j in range(len(tracks)) if j != k]
        same = [j for j in by_prompt[tr["prompt"]] if j != k]

        def context(kind, t, ref_t, loc, box_ref, gap):
            """kind D/A/R; t = candidate frame; ref_t = last (D/R) or first (A) visible frame; loc = mask at ref_t;
            gap = (g0, g1) absent run frames [g0, g1)."""
            f = {}
            # audit I-06: an unmerged duplicate of the same object (same noun, covering the reference mask) is not an
            # occluder; it is identity evidence (same_noun_* features)
            others = [j for j in others_all if not (j in same and _iou_cover(loc, tracks[j]["masks"].get(ref_t)) > 0.5)]
            pre = range(max(0, ref_t - wb), ref_t + 1) if kind != "A" else range(max(0, t - wb), t)
            post = range(t, min(T, t + wa)) if kind != "A" else range(t, min(T, t + wa))
            # --- spatial
            ov_series = {tt: _iou_cover(loc, _union_at(tracks, others, tt, shape)) for tt in range(max(0, ref_t - wb), min(T, t + wa))}
            f["ov_at"] = ov_series.get(t if kind != "A" else max(0, t - 1), 0.0)
            f["ov_hand_at"] = _iou_cover(loc, _union_at(tracks, hand_idx, t if kind != "A" else max(0, t - 1), shape)) if hand_idx else 0.0
            f["ov_trend_pre"] = _slope([ov_series.get(tt, 0.0) for tt in pre])
            post_ov = [ov_series.get(tt, 0.0) for tt in post]
            f["ov_post_mean"] = float(np.mean(post_ov)) if post_ov else 0.0
            f["free_post"] = float(np.mean([o < 0.1 for o in post_ov])) if post_ov else 0.0
            f["border_dist"] = _border_dist(box_ref)
            # outward motion: displacement of the centre toward the nearest border over the pre window
            cs = [_centre(tr["box"][tt]) for tt in pre if v[tt] and np.isfinite(tr["box"][tt]).all()]
            if len(cs) >= 2:
                d = cs[-1] - cs[0]
                c = cs[-1]
                dirs = {"l": (-d[0], c[0]), "r": (d[0], 1 - c[0]), "t": (-d[1], c[1]), "b": (d[1], 1 - c[1])}
                f["outward_motion"] = float(min(dirs.values(), key=lambda x: x[1])[0])
                f["speed_pre"] = float(np.mean(np.linalg.norm(np.diff(np.array(cs), axis=0), axis=1)) * fps)
            else:
                f["outward_motion"], f["speed_pre"] = 0.0, 0.0
            # occluder = other track with the largest overlap at t
            tt0 = t if kind != "A" else max(0, t - 1)
            occ_j, occ_v = None, 0.0
            for j in others:
                c_ = _iou_cover(loc, tracks[j]["masks"].get(tt0))
                if c_ > occ_v:
                    occ_j, occ_v = j, c_
            f["occluder_missing"] = float(occ_j is None)
            f["occ3d_front"], f["occ3d_depth_diff"], f["depth_missing"], f["occluder_approach"] = 0.0, 0.0, 1.0, 0.0
            # latest geometry frame <= ref_t where the object's own mask was not covered (MoGe/RAFT see the object,
            # not the occluder); fallback: ref_t
            g_unocc, m_unocc = ref_t, loc
            for gi in sorted([int(x) for x in S_idx if x <= ref_t], reverse=True)[:8]:
                mg_ = tr["masks"].get(gi)
                if mg_ is not None and v[gi] and _iou_cover(mg_, _union_at(tracks, others, gi, shape)) < 0.2:
                    g_unocc, m_unocc = gi, mg_
                    break
            if occ_j is not None:
                d_obj = geo_depth(g_unocc, m_unocc)
                if d_obj is None:
                    d_obj = geo_depth(ref_t, loc)
                om = tracks[occ_j]["masks"].get(tt0)
                d_occ = geo_depth(tt0, om & loc if om is not None and om.shape == loc.shape and (om & loc).sum() >= 10 else om) if om is not None else None
                if d_obj is not None and d_occ is not None and d_obj > 0:
                    f["depth_missing"] = 0.0
                    f["occ3d_depth_diff"] = float((d_obj - d_occ) / d_obj)
                    f["occ3d_front"] = float(f["occ3d_depth_diff"] > float(M.get("geo_front_margin", 0.03)))
                # relative approach: occluder centre moving toward the object's reference centre over pre window
                oc = [(tt, _centre(tracks[occ_j]["box"][tt])) for tt in pre if vis[occ_j][tt] and np.isfinite(tracks[occ_j]["box"][tt]).all()]
                if len(oc) >= 2 and cs:
                    c_ref = cs[-1]
                    d0, d1 = np.linalg.norm(oc[0][1] - c_ref), np.linalg.norm(oc[-1][1] - c_ref)
                    f["occluder_approach"] = float((d0 - d1) * fps / max(oc[-1][0] - oc[0][0], 1))
            # --- RAFT flow (geometry grid): object flow before the event, outward component, camera flow, relative
            # flow of the occluder region toward the object
            f["flow_mag_pre"], f["flow_out_pre"], f["cam_flow"], f["rel_flow_occ"], f["flow_missing"] = 0.0, 0.0, 0.0, 0.0, 1.0
            fl, fi, dt = flow_at(g_unocc)
            fs = fps / dt / max(G[1], 1)                         # geo px per step -> normalised width per second
            if fl is not None and v[g_unocc]:
                mg = mask_geo(m_unocc)
                if mg.sum() >= 4:
                    of = fl[mg]                                  # (n, 2) dx, dy in geo px
                    mean_of = of.mean(0)
                    f["flow_missing"] = 0.0
                    f["flow_mag_pre"] = float(np.linalg.norm(mean_of) * fs)
                    f["cam_flow"] = float(np.median(np.linalg.norm(fl.reshape(-1, 2), axis=1)) * fs)
                    c_ = np.array(np.nonzero(mg)).mean(1)[::-1] / np.array([G[1], G[0]])   # normalised x, y
                    dirs = {"l": (-mean_of[0], c_[0]), "r": (mean_of[0], 1 - c_[0]), "t": (-mean_of[1], c_[1]), "b": (mean_of[1], 1 - c_[1])}
                    f["flow_out_pre"] = float(min(dirs.values(), key=lambda x: x[1])[0] * fs)
                    if occ_j is not None:
                        om = tracks[occ_j]["masks"].get(tt0)
                        if om is not None:
                            og = mask_geo(om)
                            if og.sum() >= 4:
                                oc_f = fl[og].mean(0)
                                oc_c = np.array(np.nonzero(og)).mean(1)[::-1]
                                to_obj = (np.array(np.nonzero(mg)).mean(1)[::-1] - oc_c)
                                to_obj = to_obj / (np.linalg.norm(to_obj) + 1e-6)
                                f["rel_flow_occ"] = float(np.dot(oc_f - mean_of, to_obj) * fs)
            # --- temporal
            f["run_len_pre"] = 0.0
            for s_, e_ in runs:
                if s_ <= ref_t < e_:
                    f["run_len_pre"] = (e_ - s_) / fps
            f["gap_len"] = (gap[1] - gap[0]) / fps if gap else 0.0
            if kind in ("D", "R"):
                ret = [tt for tt in post if v[tt]]
                f["returns_post"] = float(bool(ret))
                f["t_return"] = (ret[0] - t) / fps if ret else W_a
            else:
                f["returns_post"], f["t_return"] = 0.0, 0.0
            rk, rf = ("vanish" if kind != "A" else "appear"), (gap[0] if kind != "A" else t)
            rs = recheck.get((tr["obj_id"], rk, rf))
            if rs is None:                                       # audit I-03: pipeline keys runs on area > 0
                near = [(abs(int(kf) - rf), val) for (oid, kk, kf), val in recheck.items()
                        if oid == tr["obj_id"] and kk == rk and abs(int(kf) - rf) <= 2]
                rs = min(near)[1] if near else None
            f["reseg_missing"] = float(rs is None)
            f["reseg_max"] = float(rs) if rs is not None else 0.5
            # --- relational
            f["hand_missing"] = float(not hand_idx)
            hp = [_iou_cover(tr["masks"].get(tt), _union_at(tracks, hand_idx, tt, shape)) for tt in pre if v[tt]] if hand_idx else []
            f["hand_ov_pre"] = float(np.mean(hp)) if hp else 0.0
            hpost = [_iou_cover(loc, _union_at(tracks, hand_idx, tt, shape)) for tt in post] if hand_idx else []
            f["hand_ov_post"] = float(np.mean(hpost)) if hpost else 0.0
            f["hand_leaves_post"] = float(bool(hpost) and hpost[0] > 0.3 and min(hpost) < 0.1)
            f["comotion"], f["inside_hand_pre"] = 0.0, 0.0
            if hand_idx and len(cs) >= 4:
                # nearest hand at ref frame
                hb = [(j, tracks[j]["box"][ref_t]) for j in hand_idx if vis[j][ref_t] and np.isfinite(tracks[j]["box"][ref_t]).all()]
                if hb:
                    j, b = min(hb, key=lambda x: np.linalg.norm(_centre(x[1]) - cs[-1]))
                    x, y, w, h = b
                    cx, cy = cs[-1]
                    f["inside_hand_pre"] = float(x <= cx <= x + w and y <= cy <= y + h)
                    hc = [_centre(tracks[j]["box"][tt]) for tt in pre if v[tt] and vis[j][tt] and np.isfinite(tracks[j]["box"][tt]).all()]
                    oc_ = [_centre(tr["box"][tt]) for tt in pre if v[tt] and vis[j][tt] and np.isfinite(tracks[j]["box"][tt]).all()]
                    if len(hc) >= 4:
                        hv, ovl = np.diff(np.array(hc), axis=0).ravel(), np.diff(np.array(oc_), axis=0).ravel()
                        if hv.std() > 1e-6 and ovl.std() > 1e-6:
                            f["comotion"] = float(np.corrcoef(hv, ovl)[0, 1])
            f["container_pre"], f["container_vis_post"] = 0.0, 0.0
            if cont_idx and cs:
                for j in cont_idx:
                    if j == k or not vis[j][ref_t]:
                        continue
                    x, y, w, h = tracks[j]["box"][ref_t]
                    if np.isfinite([x, y, w, h]).all() and x <= cs[-1][0] <= x + w and y <= cs[-1][1] <= y + h:
                        f["container_pre"] = 1.0
                        f["container_vis_post"] = float(any(vis[j][tt] for tt in post))
                        break
            f["stream_present"] = float(any(vis[j][tt] for j in stream_idx for tt in range(max(0, t - wb), min(T, t + wa)))) if stream_idx else 0.0
            # --- identity
            f["same_noun_start_post"], f["same_noun_start_dist"] = 0.0, 1.0
            for j in same:
                s_j = present_runs(vis[j])
                for s_, _ in s_j:
                    if t <= s_ < min(T, t + wa) and cs:
                        f["same_noun_start_post"] = 1.0
                        dist = float(np.linalg.norm(_centre(tracks[j]["box"][s_]) - cs[-1]))
                        f["same_noun_start_dist"] = min(f["same_noun_start_dist"], dist)
            f["same_noun_overlap_gap"] = float(any(_iou_cover(loc, tracks[j]["masks"].get(tt)) > 0.3 for j in same for tt in (range(gap[0], min(gap[1], gap[0] + wa)) if gap else [])))
            ls = tr.get("link_score")
            f["relinked_near"] = 0.0
            if ls is not None:                                   # audit I-05: the link moment, not the merged segment
                starts = [s_ for s_, _ in present_runs(np.asarray(ls) < 1.0)]
                f["relinked_near"] = float(any(abs(s_ - t) <= 2 for s_ in starts))
            f["n_same_noun_alive"] = float(sum(vis[j][t] for j in same))
            f["area_ref"] = float(tr["area"][ref_t])
            if kind == "A":
                run_areas = [tr["area"][tt] for s_, e_ in runs if s_ == t for tt in range(s_, e_)]
                f["size_ratio_first"] = float(tr["area"][t] / max(np.median(run_areas), 1e-6)) if run_areas else 1.0
            else:
                f["size_ratio_first"] = 1.0
            return f

        for i, (s, e) in enumerate(runs):
            nxt = runs[i + 1][0] if i + 1 < len(runs) else T
            if e < T:                                    # D candidate
                loc, box_ref = tr["masks"].get(e - 1), tr["box"][e - 1]
                if loc is not None and np.isfinite(box_ref).all():
                    f = context("D", e, e - 1, loc, box_ref, (e, nxt))
                    out.append(dict(track=k, prompt=tr["prompt"], obj_id=tr["obj_id"], kind="D", t=e / fps,
                                    t_c=e / fps, t_v=e / fps, **f))
                    # R candidate: explained start, overlap released later while still absent
                    occ_set = [j for j in others_all if not (j in same and _iou_cover(loc, tracks[j]["masks"].get(e - 1)) > 0.5)]
                    ov = [_iou_cover(loc, _union_at(tracks, occ_set, tt, shape)) for tt in range(e, nxt)]
                    if ov and ov[0] > 0.3:
                        for q, o in enumerate(ov):
                            if o < 0.1 and e + q + wa <= nxt:
                                fr = context("R", e + q, e - 1, loc, box_ref, (e, nxt))
                                out.append(dict(track=k, prompt=tr["prompt"], obj_id=tr["obj_id"], kind="R",
                                                t=(e + q) / fps, t_c=(e + q + wa) / fps, t_v=e / fps, **fr))
                                break
            if s > init:                                 # A candidate
                loc, box_ref = tr["masks"].get(s), tr["box"][s]
                prev_e = runs[i - 1][1] if i > 0 else 0
                if loc is not None and np.isfinite(box_ref).all():
                    f = context("A", s, s, loc, box_ref, (prev_e, s))
                    out.append(dict(track=k, prompt=tr["prompt"], obj_id=tr["obj_id"], kind="A", t=s / fps,
                                    t_c=s / fps, t_v=s / fps, **f))
    return out


# ---------------------------------------------------------------- labels
def cause_label(f: dict) -> str:
    """Heuristic cause of a NORMAL candidate (used for stratified reporting; circular with the features by design,
    which is why the pilot sheet exists)."""
    if f["reseg_max"] >= 0.5 and not f["reseg_missing"] or f["same_noun_overlap_gap"]:
        return "tracker_miss"
    if f["comotion"] > 0.5 and f["hand_ov_pre"] > 0.3:
        return "carried"
    if f["ov_at"] > 0.5 and f["returns_post"]:
        return "occlusion_return"
    if f["border_dist"] < 0.05 and f["outward_motion"] > 0:
        return "exit"
    if f["container_pre"]:
        return "container"
    if f["ov_at"] > 0.5 and not f["returns_post"]:
        return "occlusion_noreturn"
    return "other"


def match_gt(cands: list[dict], gts: list, synonyms: dict, tol: float = 0.5, unk_tol: float = 1.0,
             return_idx: bool = False):
    """gts: [(t0, t1, patterns, nouns)] of the video (empty for CN). Per-candidate label:
    'violation' = the ONE representative candidate of an expert event (noun + time + kind match; nearest in time,
    D preferred over R; audit I-04), 'unknown' = other matches of that event, candidates within unk_tol of an expert
    time, and every candidate near an event whose noun could not be extracted, 'normal' otherwise.
    return_idx: also return per-candidate gt_idx (-1 if none) and n_match (candidates that matched that event:
    instance ambiguity record)."""
    from .eval.rave import norm_noun
    n = len(cands)
    labels, gt_idx, n_match = ["normal"] * n, [-1] * n, [0] * n
    for gi, (t0, t1, pats, nouns) in enumerate(gts):
        matches = []
        for ci, c in enumerate(cands):
            near = (t0 - tol) <= c["t_c"] <= (t1 + tol) or (t0 - tol) <= c["t_v"] <= (t1 + tol)
            near_u = (t0 - unk_tol) <= c["t_c"] <= (t1 + unk_tol)
            kind_ok = ("V1" in pats and c["kind"] in ("D", "R")) or ("V2" in pats and c["kind"] == "A")
            noun = norm_noun(c["prompt"])
            grp = synonyms.get(noun, noun)
            noun_ok = bool(nouns) and (noun in nouns or grp in {synonyms.get(x, x) for x in nouns})
            if near and kind_ok and noun_ok:
                matches.append((c["kind"] != "D", abs(c["t_v"] - t0), ci))
            elif near_u and labels[ci] == "normal":
                labels[ci] = "unknown"
        if not matches:
            continue
        matches.sort()
        rep = matches[0][2]
        for _, _, ci in matches:
            n_match[ci] = len(matches)
            if ci == rep:
                if labels[ci] != "violation":
                    labels[ci], gt_idx[ci] = "violation", gi
            elif labels[ci] != "violation":
                labels[ci] = "unknown"
    return (labels, gt_idx, n_match) if return_idx else labels


def gt_all_patterns(S, ids) -> dict:
    """video_id -> [(t0, t1, patterns, nouns)] from LLM 'yes' sentences with V1/V2, any material (plan v3: scope P)."""
    from .eval.rave import pattern_list, statement_nouns, parse_times
    ids = set(ids)
    S = S[S.video_id.isin(ids) & (S.llm_conservation == "yes")]
    out = {}
    for r in S.itertuples():
        pats = frozenset(p for p in pattern_list(r.llm_patterns) if p in ("V1", "V2"))
        if not pats:
            continue
        nouns = statement_nouns(r.statement, getattr(r, "llm_object", None))
        for t0, t1 in parse_times(r.statement):
            out.setdefault(r.video_id, []).append((t0, t1, pats, nouns,
                                                   getattr(r, "llm_material", None)))
    return {k: [x[:4] for x in v] for k, v in out.items()}


# ---------------------------------------------------------------- one-step table (v2 conditional visibility model)
STEP_FEATURES = ["v_t", "run_len", "absent_len", "ov_next", "hand_next", "border", "speed", "n_same_alive"]


def step_table(P: dict, cfg: dict) -> np.ndarray:
    """Per judged track and native step t -> t+1: [track, t, v_t, v_{t+1}, features...] for the v2 model."""
    M = cfg["measure"]
    fps, T = float(P["fps"]), int(P["n_native"])
    tracks = P["tracks"]
    a_min = M.get("min_object_area", 0.001)
    shape = next((m.shape for tr in tracks for m in tr["masks"].values()), None)
    vis = [(tr["area"] >= a_min) for tr in tracks]
    hand_idx = [j for j, tr in enumerate(tracks) if tr["prompt"] in HAND]
    rows = []
    for k, tr in enumerate(tracks):
        if not judged(tr) or shape is None:
            continue
        v = vis[k]
        others = [j for j in range(len(tracks)) if j != k]
        same = [j for j in others if tracks[j]["prompt"] == tr["prompt"]]
        last_loc, last_box, run, absent, last_c = None, None, 0, 0, None
        for t in range(T - 1):
            if v[t]:
                last_loc, last_box, run, absent = tr["masks"].get(t), tr["box"][t], run + 1, 0
            else:
                run, absent = 0, absent + 1
            if last_loc is None:
                continue
            ov = _iou_cover(last_loc, _union_at(tracks, others, t + 1, shape))
            hv = _iou_cover(last_loc, _union_at(tracks, hand_idx, t + 1, shape)) if hand_idx else 0.0
            c = _centre(last_box)
            sp = float(np.linalg.norm(c - last_c) * fps) if last_c is not None and v[t] else 0.0
            last_c = c if v[t] else last_c
            rows.append([k, t, float(v[t]), float(v[t + 1]), float(v[t]), run / fps, absent / fps, ov, hv,
                         _border_dist(last_box), sp, float(sum(vis[j][t] for j in same))])
    return np.array(rows, np.float32) if rows else np.zeros((0, 4 + len(STEP_FEATURES)), np.float32)
