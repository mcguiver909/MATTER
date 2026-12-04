"""SAM 3.1 video tracking wrapper (facebookresearch/sam3, version 'sam3.1').

API checked against the official repository (Dec 2026):
  build_sam3_multiplex_video_predictor(...)
  handle_request(start_session / add_prompt / reset_session / close_session)
  handle_stream_request(propagate_in_video) -> per-frame outputs with
     out_obj_ids, out_probs (detector score per object), out_boxes_xywh (normalised), out_binary_masks
  The tracker score (obj_id_to_tracker_score) is used internally but NOT returned in the
  outputs dict of the checked version, so `tracker_prob` is NaN unless a later version exposes it.
  start_session accepts offload_video_to_cpu / offload_state_to_cpu (memory on 24 GB GPUs).

NOTE: the meaning of `out_probs` and of the tracker score, and how they are updated while
tracking, must be checked on the installed version before using them as c_trk (plan §4.6).
"""
from __future__ import annotations
import time
import numpy as np


class Sam3Tracker:
    def __init__(self, cfg: dict):
        import torch
        from sam3.model_builder import build_sam3_multiplex_video_predictor
        c = cfg["perception"]["sam3"]
        self.cfg = c
        self.predictor = build_sam3_multiplex_video_predictor(
            max_num_objects=c["max_num_objects"],
            use_fa3=c["use_fa3"],
            default_output_prob_thresh=c["output_prob_thresh"],
        )
        self.torch = torch

    def track(self, video_path: str, prompts: list[str], downsample: int = 4) -> dict:
        """Track every prompt separately (a text prompt needs a fresh session state).

        Returns dict prompt -> {frame_index -> dict(obj_ids, probs, boxes, masks[N,h,w] bool)}.
        Masks are downsampled by `downsample` (nearest) to keep storage small.
        """
        P = self.predictor
        out = {}
        t0 = time.time()
        sess = P.handle_request(dict(type="start_session", resource_path=str(video_path),
                                     offload_video_to_cpu=self.cfg.get("offload_video_to_cpu", True),
                                     offload_state_to_cpu=self.cfg.get("offload_state_to_cpu", False)))
        sid = sess["session_id"]
        try:
            for k, text in enumerate(prompts):
                if k:
                    P.handle_request(dict(type="reset_session", session_id=sid))
                P.handle_request(dict(type="add_prompt", session_id=sid, frame_index=0, text=text))
                per = {}
                for resp in P.handle_stream_request(dict(type="propagate_in_video", session_id=sid)):
                    o = resp["outputs"]
                    m = np.asarray(o["out_binary_masks"], dtype=bool)
                    if m.ndim == 3 and downsample > 1:
                        m = m[:, ::downsample, ::downsample]
                    per[int(resp["frame_index"])] = dict(
                        obj_ids=np.asarray(o["out_obj_ids"]), probs=np.asarray(o["out_probs"], np.float32),
                        tracker_probs=np.asarray(o.get("out_tracker_probs", np.full(len(o["out_obj_ids"]), np.nan)),
                                                 np.float32),
                        boxes=np.asarray(o["out_boxes_xywh"], np.float32), masks=m)
                out[text] = per
        finally:
            P.handle_request(dict(type="close_session", session_id=sid))
        out["_seconds"] = time.time() - t0
        return out


def to_tracks(per_prompt: dict, n_frames: int, min_area_frac: float) -> list[dict]:
    """Flatten SAM output into object tracks: one dict per (prompt, obj_id) with per-frame arrays.

    area_frac[t] (0 if absent), prob[t], tracker_prob[t], box[t,4], mask frames kept sparse.
    """
    tracks = []
    for text, per in per_prompt.items():
        if text.startswith("_"):
            continue
        ids = sorted({int(i) for f in per.values() for i in f["obj_ids"]})
        for oid in ids:
            area = np.zeros(n_frames, np.float32)
            prob = np.full(n_frames, np.nan, np.float32)
            tprob = np.full(n_frames, np.nan, np.float32)
            box = np.full((n_frames, 4), np.nan, np.float32)
            masks = {}
            for t, f in per.items():
                if t >= n_frames:
                    continue
                hit = np.where(f["obj_ids"] == oid)[0]
                if len(hit):
                    j = hit[0]
                    m = f["masks"][j]
                    a = m.mean()
                    if a < min_area_frac:
                        continue
                    area[t], prob[t], tprob[t], box[t] = a, f["probs"][j], f["tracker_probs"][j], f["boxes"][j]
                    masks[t] = m
            if (area > 0).any():
                tracks.append(dict(prompt=text, obj_id=oid, area=area, prob=prob, tracker_prob=tprob,
                                   box=box, masks=masks))
    return tracks
