"""Existence E and its observability U^E with persistent vs transient vanishing (plan §4.1, v3.9).

A missing mask is not vanishing. A disappearance at t_a is verified only if, during its check window,
(i) the last location is not covered by another mask (occlusion), (ii) the object was not leaving the
frame, and (iii) re-segmentation of the last location finds nothing.
  - persistent vanishing (never back, or gap >= 1 s): window = [t_a, t_a + 1 s)
  - transient vanishing (back after gap g < 1 s): window = the gap [t_a, t_b); the reappearance at t_b
    is a separate 0->1 transition with its own check.
Gaps shorter than min_gap_frames are segmentation flicker (handled by the noise rule).
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class Transition:
    kind: str            # "vanish" | "appear"
    t_index: int         # frame index of the transition (last present / first present frame)
    gap_end: int | None  # for transient vanishing: first frame present again
    transient: bool
    verified: bool
    c_meas: float        # 1 - max re-segmentation score during the check window
    reason: str


def present_runs(present: np.ndarray):
    """(start, end_exclusive) runs where present is True."""
    p = np.concatenate([[0], present.astype(int), [0]])
    d = np.diff(p)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def _leaving(boxes: np.ndarray, e: int, edge_frac: float, k: int = 4) -> bool:
    """Last box within the edge band AND the box centre moved toward that edge over the last k frames
    (plan §4.1: '마지막 위치가 가장자리 5% 안이고 그쪽으로 움직였는가')."""
    b = boxes[e - 1]
    if not _near_edge(b, edge_frac):
        return False
    hist = [boxes[t] for t in range(max(0, e - 1 - k), e) if np.all(np.isfinite(boxes[t]))]
    if len(hist) < 2:
        return True                        # no motion history: be conservative (not a verified vanish)
    c0 = np.array([hist[0][0] + hist[0][2] / 2, hist[0][1] + hist[0][3] / 2])
    c1 = np.array([hist[-1][0] + hist[-1][2] / 2, hist[-1][1] + hist[-1][3] / 2])
    v = c1 - c0
    x, y, w, h = b
    toward = []
    if x < edge_frac:
        toward.append(-v[0])
    if x + w > 1 - edge_frac:
        toward.append(v[0])
    if y < edge_frac:
        toward.append(-v[1])
    if y + h > 1 - edge_frac:
        toward.append(v[1])
    return max(toward) > 1e-3              # moved toward the edge it touches (a still object at the edge can vanish)


def _near_edge(box, edge_frac):
    if box is None or not np.all(np.isfinite(box)):
        return False
    x, y, w, h = box
    return x < edge_frac or y < edge_frac or x + w > 1 - edge_frac or y + h > 1 - edge_frac


def _checked(keys, kind: str, t: int) -> bool:
    return any((kind, t + d) in keys for d in (-1, 0, 1))


def detect_transitions(present: np.ndarray, fps: float, box: np.ndarray, occluded: np.ndarray,
                       reseg_score: np.ndarray, edge_frac: float = 0.05, persistent_s: float = 1.0,
                       min_gap_frames: int = 3, reseg_thresh: float = 0.5,
                       revealed: np.ndarray | None = None, checked_keys: set | None = None,
                       min_run: int = 0, min_obs: int = 0, edge_fn=None) -> list[Transition]:
    """present[t]: mask present; box[t]: normalised xywh; occluded[t]: last location covered by another mask;
    reseg_score[t]: best score of a same-name mask re-segmented at the last location (0 if none);
    revealed[t]: the mask first seen at t was covered by another object just before (occlusion released).

    v1b (12/09, prereg §17; off when checked_keys is None and min_run = min_obs = 0):
      - checked_keys: {(kind, frame)} with a crop re-segmentation; a candidate without one is not verified
        ("unchecked") instead of reading the missing score as 0 = "nothing found" (c_meas = 1)
      - min_run: the object must be visible for at least min_run frames before vanishing / after appearing
        ("short_run"), so a single flickering mask cannot make an event
      - min_obs: the check window (after a persistent vanish, before an appearance) must cover at least min_obs
        frames inside the video ("truncated"); transient gaps keep their own window
    v2geo (12/11): edge_fn(kind, frame) -> True / False / None replaces the 2D edge rule when it returns a bool
      (RAFT: the object's own flow carries it out of / into the frame); None keeps the 2D rule."""
    T = len(present)
    win = int(round(persistent_s * fps))
    out = []
    runs = present_runs(present)
    for k, (s, e) in enumerate(runs):
        if e >= T:
            continue  # present until the end: no vanishing
        nxt = runs[k + 1][0] if k + 1 < len(runs) else None
        gap = (nxt - e) if nxt is not None else T - e
        if nxt is not None and gap < min_gap_frames:
            continue  # flicker
        transient = nxt is not None and gap < win
        lo, hi = e, (nxt if transient else min(T, e + win))
        last_box = box[e - 1]
        occ = bool(occluded[lo:hi].any())
        edge = _leaving(box, e, edge_frac)
        if edge_fn is not None and edge:
            ef = edge_fn("vanish", e - 1)
            if ef is not None:
                edge = bool(ef)
        rs = float(np.nanmax(reseg_score[lo:hi])) if hi > lo else 0.0
        found = rs >= reseg_thresh
        ok = not (occ or edge or found) and hi > lo
        reason = "ok" if ok else ("occluded" if occ else "edge" if edge else "reseg_found" if found else "short")
        if ok and checked_keys is not None and not _checked(checked_keys, "vanish", e):
            ok, reason = False, "unchecked"
        if ok and min_run and e - s < min_run:
            ok, reason = False, "short_run"
        if ok and min_obs and not transient and hi - lo < min_obs:
            ok, reason = False, "truncated"
        out.append(Transition("vanish", e - 1, nxt if transient else None, transient, ok, 1.0 - max(rs, 0.0), reason))
    # appearances (including reappearance after a transient gap)
    for k, (s, e) in enumerate(runs):
        if s == 0:
            continue
        prev_end = runs[k - 1][1] if k > 0 else None
        if prev_end is not None and s - prev_end < min_gap_frames:
            continue
        lo, hi = max(0, s - win), s
        if prev_end is not None:
            lo = max(lo, prev_end)
        occ = bool(occluded[lo:hi].any()) or (revealed is not None and bool(revealed[s]))
        edge = _near_edge(box[s], edge_frac)
        if edge_fn is not None and edge:
            ef = edge_fn("appear", s)
            if ef is not None:
                edge = bool(ef)
        rs = float(np.nanmax(reseg_score[lo:hi])) if hi > lo else 0.0
        found = rs >= reseg_thresh
        ok = not (occ or edge or found) and hi > lo
        reason = "ok" if ok else ("occluded" if occ else "edge" if edge else "reseg_found" if found else "short")
        back = prev_end is not None and (s - prev_end) < win          # reappearance after a transient gap
        if ok and checked_keys is not None and not _checked(checked_keys, "appear", s):
            ok, reason = False, "unchecked"
        if ok and min_run and e - s < min_run:
            ok, reason = False, "short_run"
        if ok and min_obs and not back and hi - lo < min_obs:
            ok, reason = False, "truncated"
        out.append(Transition("appear", s, None, back, ok, 1.0 - max(rs, 0.0), reason))
    return sorted(out, key=lambda x: x.t_index)


def occlusion_flags(track_masks: dict, other_masks: list[dict], n_frames: int, last_box_masks: dict | None = None):
    """occluded[t] = the object's last-seen mask region overlaps any other object's mask at t (>30%)."""
    occ = np.zeros(n_frames, bool)
    last = None
    for t in range(n_frames):
        if t in track_masks:
            last = track_masks[t]
            continue
        if last is None:
            continue
        for om in other_masks:
            m = om.get(t)
            if m is not None and m.shape == last.shape and (m & last).sum() > 0.3 * max(last.sum(), 1):
                occ[t] = True
                break
    return occ
