"""Interaction evidence -> material-transfer relations e_ij = (i, j, k, t_s, t_e, c) (plan §4.2).

Evidence of an action is detected separately from its outcome (no circularity: the outcome is never
used as evidence, so "poured but the level did not rise" stays decidable).

Common combination rule for all three kinds
  1. per frame, each evidence term gives a score in [0, 1] (0 if absent)
  2. the frame is "on" when every term is present  (AND; frame score = min of the terms)
  3. gaps of at most `gap_s` are bridged (hysteresis against single-frame mask dropouts)
  4. runs of at least `min_s` become relations, [t_s, t_e) = run start / end
  5. c = min(median frame score within the run, fraction of frames that were truly on)

  pour : stream touches two containers in the same frame; upper one = source (tilt > tilt_min or
         tap/dripper), lower one = sink. Without a stream mask, downward RAFT flow in the gap between
         a tilted source and a sink is weak evidence (score capped at `flow_only_c`): the relation still
         widens 𝒜 (fewer false alarms) but its low c keeps V6 below τ_C, i.e. Unknown (plan §4.6).
  wipe : tool (cloth / sponge / hand) touches the liquid in 2D, |depth gap| < depth_rel, tool moving
  cut  : knife touches the object and the flow inside the knife mask points into the object
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import numpy as np


@dataclass
class Relation:
    src: int | None   # track index of source container (None for tap / unknown)
    dst: int          # track index of sink container / affected object
    kind: str         # pour | wipe | cut
    t_s: float
    t_e: float
    c: float
    evidence: str = "mask"   # mask | flow (stream evidence type for pour)

    def roles(self) -> dict:
        """Role sign per track: +1 expected increase, -1 expected decrease, 0 count change."""
        if self.kind == "pour":
            r = {self.dst: +1}
            if self.src is not None:
                r[self.src] = -1
            return r
        if self.kind == "wipe":
            return {self.dst: -1}
        return {self.dst: 0}

    def as_dict(self):
        return asdict(self)


# ------------------------------------------------------------------ helpers
def runs(flag: np.ndarray, max_gap: int = 0):
    """[start, end) runs of True, bridging False gaps of length <= max_gap."""
    f = np.asarray(flag, bool).copy()
    if max_gap > 0 and f.any():
        idx = np.where(f)[0]
        for a, b in zip(idx[:-1], idx[1:]):
            if 1 < b - a <= max_gap + 1:
                f[a:b] = True
    p = np.diff(np.concatenate([[0], f.astype(int), [0]]))
    return list(zip(np.where(p == 1)[0], np.where(p == -1)[0]))


def touch(a, b, dil: int = 3) -> bool:
    if a is None or b is None or a.shape != b.shape:
        return False
    import cv2
    k = np.ones((dil, dil), np.uint8)
    return bool((cv2.dilate(a.astype(np.uint8), k) & b.astype(np.uint8)).any())


def centroid(m):
    if m is None or not m.any():
        return None
    ys, xs = np.nonzero(m)
    return np.array([ys.mean(), xs.mean()])


def mask_motion(masks: dict, n_frames: int, fps: float, diag: float) -> np.ndarray:
    """Centroid speed in frame diagonals per second (0 where undefined)."""
    v = np.zeros(n_frames)
    prev = None
    for t in range(n_frames):
        c = centroid(masks.get(t))
        if c is not None and prev is not None:
            v[t] = np.linalg.norm(c - prev[1]) / max(t - prev[0], 1) * fps / diag
        if c is not None:
            prev = (t, c)
    return v


def tilt_series(masks: dict, n_frames: int) -> np.ndarray:
    from .liquid import container_geometry
    out = np.full(n_frames, np.nan)
    for t, m in masks.items():
        if t < n_frames and m is not None and m.sum() >= 20:
            g = container_geometry(m)
            out[t] = g["tilt"] if g["tilt_reliable"] else np.nan   # unknown tilt never counts as pouring
    return out


def _relations(on: np.ndarray, score: np.ndarray, fps: float, min_s: float, gap_s: float, make):
    rels = []
    for a, b in runs(on, int(round(gap_s * fps))):
        if (b - a) / fps < min_s:
            continue
        frac = float(on[a:b].mean())
        med = float(np.median(score[a:b][on[a:b]])) if on[a:b].any() else 0.0
        rels.append(make(a / fps, b / fps, min(med, frac), a, b))
    return rels


# ------------------------------------------------------------------ pour
def detect_pour(stream: dict | None, containers: dict, n_frames: int, fps: float, *, taps: dict | None = None,
                stream_prob: np.ndarray | None = None, flows: dict | None = None, flow_scale: float = 0.5,
                tilt_min: float = 20.0, min_s: float = 0.3, gap_s: float = 0.2, flow_only_c: float = 0.4,
                flow_min_px: float = 1.0, contents: dict | None = None, touch_frac: float = 0.01,
                tilt_unknown_c: float = 0.5) -> list[Relation]:
    """containers: {track_index: {t: mask}}; taps: {track_index: {t: mask}} (tap / dripper / faucet).
    stream: {t: mask} union of 'stream of liquid' tracks, or None. flows: {t: (h, w, 2) flow at flow_scale}.
    contents: {container: {t: mask}} liquid held by each container; the stream touching the liquid counts as
    touching its container (fix F5: a stream leaving the liquid surface of a bowl). Touch dilation scales with
    the mask size (touch_frac of the diagonal, at least 3 px). A source whose tilt is unknown (round mask, no
    reliable axis) is accepted with confidence capped at tilt_unknown_c (V6 then stays below τ_C, but the
    relation still widens the admissible change). The outcome (level change) is never used as evidence.
    Returns relations with src/dst = container track indices."""
    tilts = {k: tilt_series(m, n_frames) for k, m in containers.items()}
    shape = next((m.shape for d in containers.values() for m in d.values() if m is not None), None)
    dil = max(3, int(round(touch_frac * float(np.hypot(*shape))))) if shape is not None else 3
    dil += 1 - dil % 2                                   # odd kernel

    def touch_c(sm, k, t):
        if touch(sm, containers[k].get(t), dil):
            return True
        return contents is not None and k in contents and touch(sm, contents[k].get(t), dil)
    pair_on: dict = {}
    for t in range(n_frames):
        s = None if stream is None else stream.get(t)
        cand = []                                   # (src, dst, score, evidence)
        if s is not None and s.any():
            touching = [k for k in containers if touch_c(s, k, t)]
            p_s = 1.0 if stream_prob is None or not np.isfinite(stream_prob[t]) else float(stream_prob[t])
            tap_src = [k for k, m in (taps or {}).items() if touch(s, m.get(t), dil)]
            for dst in touching:
                cd = centroid(containers[dst].get(t))
                for src in touching:
                    if src == dst:
                        continue
                    cs = centroid(containers[src].get(t))
                    if cs is None or cd is None or cs[0] >= cd[0]:
                        continue
                    tl = tilts[src][t]
                    if np.isfinite(tl):
                        if tl <= tilt_min:
                            continue
                        sc = min(p_s, min(1.0, tl / (2 * tilt_min)))
                    else:
                        sc = min(p_s, tilt_unknown_c)    # tilt unknown: weak evidence only
                    cand.append((src, dst, sc, "mask"))
                for tp in tap_src:
                    cand.append((("tap", tp), dst, p_s, "mask"))
        elif flows is not None and t in flows:
            # weak evidence: tilted upper container + lower container + downward flow in the gap
            f = flows[t]
            for src, ms in containers.items():
                tl = tilts[src][t]
                if not (np.isfinite(tl) and tl > tilt_min) or ms.get(t) is None:
                    continue
                for dst, md in containers.items():
                    if dst == src or md.get(t) is None:
                        continue
                    gap = _gap_region(ms[t], md[t])
                    if gap is None:
                        continue
                    y0, y1, x0, x1 = [int(round(v * flow_scale)) for v in gap]
                    reg = f[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)]
                    if reg.size and np.median(reg[..., 1]) > flow_min_px * flow_scale:
                        cand.append((src, dst, flow_only_c, "flow"))
        for src, dst, sc, ev in cand:
            key = (src, dst, ev)
            arr = pair_on.setdefault(key, np.zeros(n_frames))
            arr[t] = max(arr[t], sc)
    rels = []
    for (src, dst, ev), sc in pair_on.items():
        on = sc > 0
        s_idx = None if isinstance(src, tuple) else src
        rels += _relations(on, sc, fps, min_s, gap_s,
                           lambda ts, te, c, a, b, s_idx=s_idx, dst=dst, ev=ev:
                           Relation(s_idx, dst, "pour", ts, te, c if ev == "mask" else min(c, flow_only_c), ev))
    # mask evidence wins over flow evidence for the same (src, dst) when they overlap in time
    mask_rels = [r for r in rels if r.evidence == "mask"]
    out = list(mask_rels)
    for r in rels:
        if r.evidence == "flow" and not any(m.dst == r.dst and m.t_s < r.t_e and r.t_s < m.t_e for m in mask_rels):
            out.append(r)
    return sorted(out, key=lambda r: (r.dst, r.t_s))


def _gap_region(m_src, m_dst):
    """Image box between the bottom of the upper (source) mask and the top of the lower (sink) mask."""
    ys, xs = np.nonzero(m_src)
    yd, xd = np.nonzero(m_dst)
    if len(ys) == 0 or len(yd) == 0:
        return None
    y0, y1 = ys.max(), yd.min()
    if y1 - y0 < 2:
        return None
    x0, x1 = max(xs.min(), xd.min()), min(xs.max(), xd.max())
    if x1 <= x0:
        x0, x1 = min(xs.max(), xd.min()), max(xs.max(), xd.min())
    return y0, y1, x0, x1


# ------------------------------------------------------------------ wipe
def detect_wipe(tool: dict, liquid: dict, n_frames: int, fps: float, *, depth: dict | None = None,
                depth_rel: float = 0.05, motion_min: float = 0.05, diag: float = 1.0,
                min_s: float = 0.3, gap_s: float = 0.2, dst: int = -1) -> list[Relation]:
    """depth: {t: (H, W) depth map at mask resolution}, optional (sampled frames only; frames without depth
    pass the depth test only if no depth is available at all)."""
    motion = mask_motion(tool, n_frames, fps, diag)
    on = np.zeros(n_frames, bool)
    for t in range(n_frames):
        a, b = tool.get(t), liquid.get(t)
        if not touch(a, b) or motion[t] < motion_min:
            continue
        if depth:
            dt = _nearest(depth, t)
            if dt is not None and a.shape == dt.shape:
                za, zb = np.nanmedian(dt[a]), np.nanmedian(dt[b])
                if np.isfinite(za) and np.isfinite(zb) and abs(za - zb) > depth_rel * max(abs(zb), 1e-6):
                    continue
        on[t] = True
    return _relations(on, on.astype(float), fps, min_s, gap_s,
                      lambda ts, te, c, a, b: Relation(None, dst, "wipe", ts, te, c))


def _nearest(d: dict, t: int, max_dt: int = 10):
    if not d:
        return None
    k = min(d, key=lambda x: abs(x - t))
    return d[k] if abs(k - t) <= max_dt else None


# ------------------------------------------------------------------ cut
def detect_cut(knife: dict, obj: dict, n_frames: int, fps: float, *, flows: dict | None = None,
               flow_scale: float = 0.5, min_s: float = 0.2, gap_s: float = 0.2, flow_min_px: float = 0.5,
               dst: int = -1) -> list[Relation]:
    """Knife in contact with the object and moving into it (mean flow inside the knife mask has a positive
    component toward the object centroid). Without flow, centroid motion toward the object is used."""
    on = np.zeros(n_frames, bool)
    prev = None
    for t in range(n_frames):
        k, o = knife.get(t), obj.get(t)
        ck, co = centroid(k), centroid(o)
        cur = (t, ck) if ck is not None else None
        if not touch(k, o) or ck is None or co is None:
            prev = cur or prev
            continue
        to_obj = (co - ck) / (np.linalg.norm(co - ck) + 1e-6)
        ft = _nearest(flows, t, 3) if flows else None
        if ft is not None:
            ks = _down(k, ft.shape[:2])
            if ks.any():
                v = ft[ks].mean(0)[::-1] / flow_scale         # (dy, dx) in full-res px
                on[t] = float(v @ to_obj) > flow_min_px
        elif prev is not None:
            v = (ck - prev[1]) / max(t - prev[0], 1)
            on[t] = float(v @ to_obj) > 0 or abs(v[0]) > 0.5   # blade pressing in or moving down
        prev = cur or prev
    return _relations(on, on.astype(float), fps, min_s, gap_s,
                      lambda ts, te, c, a, b: Relation(None, dst, "cut", ts, te, c))


def _down(m, shape):
    import cv2
    return cv2.resize(m.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
