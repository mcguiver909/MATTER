"""SAM 3.1 video tracking wrapper (facebookresearch/sam3 @ 31cb7e6, checkpoint facebook/sam3.1).

Checked against the official code (sam3/model/sam3_video_inference.py, sam3_multiplex_tracking.py):
  * `out_probs` is `obj_id_to_score`, the *detection score when the object was first detected* — it is
    constant along a track and is NOT a per-frame tracking confidence.
  * the per-frame tracker score (`obj_id_to_sam2_score` / `obj_id_to_tracker_score`) is computed but not
    returned. We wrap `_postprocess_output` to add it as `out_tracker_probs`; c_trk uses it when present
    and falls back to `out_probs` otherwise (recorded per video in `score_source`).
  * propagate_in_video accepts propagation_direction ("both" | "forward" | "backward"),
    start_frame_index and max_frame_num_to_track; start_session accepts a video path or a list of PIL images.

Plan §4.1 / A2:
  * tracking starts at the frame where the object is best visible (pass 1 finds it, pass 2 tracks from it
    in both directions) — `sam3.start_frame: best | first`
  * re-detection every `redetect_every_s` (fresh short forward passes from k·Δ). New masks are linked to
    existing IDs later by Hungarian matching (perception/linking.py). Set 0 if SAM 3.1's per-frame detector
    already makes it redundant (to be checked in the pilot, plan §4.6 ⑤).
  * disappearance re-check: crops around the last location are re-segmented over the confirmation window
    (`recheck`), the max same-name score feeds c_meas = 1 − score.
"""
from __future__ import annotations
import time
import re
import numpy as np


def _patch_tracker_scores(predictor) -> bool:
    """Expose the per-frame tracker score in the outputs dict. Returns True if a patch was applied."""
    patched = False
    seen = set()
    stack = [predictor]
    while stack:
        obj = stack.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        fn = getattr(type(obj), "_postprocess_output", None)
        if fn is not None and not getattr(fn, "_matter_patched", False):
            orig = fn

            def wrapped(self, inference_state, out, *a, _orig=orig, **k):
                res = _orig(self, inference_state, out, *a, **k)
                score = out.get("obj_id_to_sam2_score") or out.get("obj_id_to_tracker_score") or {}
                ids = res.get("out_obj_ids", [])
                res["out_tracker_probs"] = np.array([float(score.get(int(i), np.nan)) for i in ids], np.float32)
                return res

            wrapped._matter_patched = True
            setattr(type(obj), "_postprocess_output", wrapped)
            patched = True
        for name in ("model", "predictor", "tracker", "_model"):
            child = getattr(obj, name, None)
            if child is not None and not isinstance(child, (int, float, str)):
                stack.append(child)
    return patched


def _tolerant_init_state(predictor) -> bool:
    """SAM 3.1's base predictor always passes offload_state_to_cpu to model.init_state, but the multiplex
    model's init_state does not take it (TypeError at start_session). Wrap init_state so keyword arguments it
    does not declare are dropped. Returns True if a wrapper was installed."""
    import inspect
    model = getattr(predictor, "model", None)
    fn = getattr(model, "init_state", None)
    if fn is None:
        return False
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    if any(p.kind == p.VAR_KEYWORD for p in params.values()):
        return False
    allowed = set(params)

    def init_state(*a, _orig=fn, **k):
        return _orig(*a, **{key: v for key, v in k.items() if key in allowed})

    model.init_state = init_state
    return True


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
        self.patched = _patch_tracker_scores(self.predictor)
        self.dropped_init_kwargs = _tolerant_init_state(self.predictor)
        # The SAM 3.1 builder is tuned for 80 GB cards: the detector grounds 16 frames per batch and the
        # postprocessing waits for 16 frames. On a 24 GB RTX 3090 this alone runs out of memory, so both are
        # set from the config (results are the same; only the batching changes).
        # grounding_batch_size <= 1 turns batched grounding off: the detector then runs frame by frame (the
        # single-GPU path), which also avoids an empty-chunk IndexError of the batched path in this SAM 3.1
        # version (chunk_end is clipped to the tracking bound, so a chunk can start at that bound).
        m = getattr(self.predictor, "model", None)
        gbs = int(c.get("grounding_batch_size", 1))
        if m is not None and hasattr(m, "use_batched_grounding"):
            m.use_batched_grounding = gbs > 1
        if m is not None and hasattr(m, "batched_grounding_batch_size") and gbs > 1:
            m.batched_grounding_batch_size = gbs
        if m is not None and hasattr(m, "postprocess_batch_size"):
            m.postprocess_batch_size = int(c.get("postprocess_batch_size", 4))
        self.torch = torch

    # ------------------------------------------------------------------ helpers
    def _ctx(self):
        """inference_mode + bfloat16 autocast, as in the official SAM 3 video examples (fp32 activations of the
        detector + tracker over a whole clip do not fit a 24 GB card next to the other models)."""
        import contextlib
        st = contextlib.ExitStack()
        st.enter_context(self.torch.inference_mode())
        if self.cfg.get("autocast_bf16", True):
            st.enter_context(self.torch.autocast(device_type="cuda", dtype=self.torch.bfloat16))
        return st

    def _start(self, resource):
        """start_session; options the installed predictor does not accept are dropped (SAM 3.1 multiplex
        init_state has no offload_state_to_cpu) and remembered for later sessions."""
        req = dict(type="start_session", resource_path=resource,
                   offload_video_to_cpu=self.cfg.get("offload_video_to_cpu", True),
                   offload_state_to_cpu=self.cfg.get("offload_state_to_cpu", False))
        for k in getattr(self, "_unsupported", set()):
            req.pop(k, None)
        while True:
            try:
                with self._ctx():
                    return self.predictor.handle_request(req)["session_id"]
            except TypeError as e:
                m = re.search(r"unexpected keyword argument '(\w+)'", str(e))
                if not m or m.group(1) not in req or m.group(1) in ("type", "resource_path"):
                    raise
                self._unsupported = getattr(self, "_unsupported", set()) | {m.group(1)}
                req.pop(m.group(1))

    def _propagate(self, sid, text, frame, direction="both", max_frames=None, downsample=4):
        P = self.predictor
        req = dict(type="propagate_in_video", session_id=sid, propagation_direction=direction,
                   start_frame_index=int(frame))
        if max_frames is not None:
            req["max_frame_num_to_track"] = int(max_frames)
        per = {}
        with self._ctx():
            P.handle_request(dict(type="add_prompt", session_id=sid, frame_index=int(frame), text=text))
            responses = list(self._stream(req))
        for resp in responses:
            o = resp["outputs"]
            m = np.asarray(o["out_binary_masks"], dtype=bool)
            if m.ndim == 3 and downsample > 1:
                m = m[:, ::downsample, ::downsample]
            n = len(o["out_obj_ids"])
            per[int(resp["frame_index"])] = dict(
                obj_ids=np.asarray(o["out_obj_ids"]), probs=np.asarray(o["out_probs"], np.float32),
                tracker_probs=np.asarray(o.get("out_tracker_probs", np.full(n, np.nan)), np.float32),
                boxes=np.asarray(o["out_boxes_xywh"], np.float32), masks=m)
        return per

    def _stream(self, req):
        """Consume propagate_in_video inside the autocast context, moving every output to CPU right away so
        per-frame masks do not accumulate on the GPU."""
        for resp in self.predictor.handle_stream_request(req):
            o = resp["outputs"]
            out = {}
            for k, v in o.items():
                if hasattr(v, "detach"):
                    v = v.detach().float().cpu().numpy() if v.dtype.is_floating_point else v.detach().cpu().numpy()
                out[k] = v
            yield dict(resp, outputs=out)

    # ------------------------------------------------------------------ main
    def track(self, video_path: str, prompts: list[str], n_frames: int, fps: float, downsample: int = 4,
              frames: np.ndarray | None = None) -> dict:
        """prompt -> {"main": {frame -> dets}, "redetect": [{frame -> dets}, ...]} (+ "_seconds", "_meta").

        With sam_fps set (and the native frames given), SAM runs on every k-th frame (k = round(fps / sam_fps))
        and each result is held for the k native frames that follow it, so every native frame index still
        has detections. MATTER measures at 4 fps, so tracking at ~8 fps keeps every measured frame."""
        sam_fps = float(self.cfg.get("sam_fps") or 0)
        stride = max(1, int(round(fps / sam_fps))) if (sam_fps > 0 and frames is not None) else 1
        if stride > 1:
            from PIL import Image
            idx = list(range(0, n_frames, stride))
            out = self._track(lambda: self._start([Image.fromarray(frames[i]) for i in idx]),
                              prompts, len(idx), fps / stride, downsample)
            for text, v in out.items():
                if text.startswith("_"):
                    continue
                v["main"] = _expand(v["main"], idx, stride, n_frames)
                v["redetect"] = [_expand(r, idx, stride, n_frames) for r in v["redetect"]]
                v["start_frame"] = idx[v["start_frame"]] if v["start_frame"] < len(idx) else 0
            out["_meta"]["sam_stride"] = stride
            return out
        out = self._track(lambda: self._start(str(video_path)), prompts, n_frames, fps, downsample)
        out["_meta"]["sam_stride"] = 1
        return out

    def _track(self, start, prompts, n_frames, fps, downsample):
        P = self.predictor
        out, t0 = {}, time.time()
        sid = start()
        try:
            for k, text in enumerate(prompts):
                if k:
                    P.handle_request(dict(type="reset_session", session_id=sid))
                per = self._propagate(sid, text, 0, "forward", downsample=downsample)
                start = 0
                if self.cfg.get("start_frame", "best") == "best" and per:
                    score = {t: float(np.nansum(d["probs"] * d["masks"].reshape(len(d["probs"]), -1).mean(1)))
                             for t, d in per.items() if len(d["probs"])}
                    start = max(score, key=score.get) if score else 0
                    if start > 0:
                        P.handle_request(dict(type="reset_session", session_id=sid))
                        per = self._propagate(sid, text, start, "both", downsample=downsample)
                red = []
                step = int(round(self.cfg.get("redetect_every_s", 0) * fps))
                if step > 0:
                    hs = self.cfg.get("redetect_horizon_s")
                    horizon = max(int(round(hs * fps)), 1) if hs else max(step * 2, 1)
                    for f in range(step, n_frames, step):
                        P.handle_request(dict(type="reset_session", session_id=sid))
                        red.append(self._propagate(sid, text, f, "forward", horizon, downsample))
                out[text] = dict(main=per, redetect=red, start_frame=start)
        finally:
            P.handle_request(dict(type="close_session", session_id=sid))
        out["_seconds"] = time.time() - t0
        out["_meta"] = dict(score_source="tracker" if self.patched else "detection(first-frame)")
        return out

    def recheck(self, frames: np.ndarray, text: str, box_xywh_norm, t_lo: int, t_hi: int, pad: float = 0.5,
                stride: int = 2) -> float:
        """Max same-name score when crops around the last location are re-segmented over [t_lo, t_hi)."""
        from PIL import Image
        if t_hi <= t_lo:
            return 0.0
        H, W = frames.shape[1:3]
        x, y, w, h = box_xywh_norm
        cx, cy = (x + w / 2) * W, (y + h / 2) * H
        hw, hh = max(w * W * (1 + pad), 32) / 2, max(h * H * (1 + pad), 32) / 2
        x0, x1 = int(max(cx - hw, 0)), int(min(cx + hw, W))
        y0, y1 = int(max(cy - hh, 0)), int(min(cy + hh, H))
        crops = [Image.fromarray(frames[t, y0:y1, x0:x1]) for t in range(t_lo, t_hi, stride)]
        if not crops:
            return 0.0
        sid = self._start(crops)
        try:
            per = self._propagate(sid, text, 0, "forward", downsample=8)
        finally:
            self.predictor.handle_request(dict(type="close_session", session_id=sid))
        best = 0.0
        for d in per.values():
            if len(d["probs"]):
                best = max(best, float(np.nanmax(d["probs"])))
        return best


def _expand(per: dict, idx: list[int], stride: int, n_frames: int) -> dict:
    """Map SAM results on the sub-sampled sequence (keys 0..len(idx)-1) back to native frame indices, holding
    each result for the `stride` native frames it stands for."""
    out = {}
    for j, d in per.items():
        if j >= len(idx):
            continue
        s0 = idx[j]
        for t in range(s0, min(s0 + stride, n_frames)):
            out[t] = d
    return out


def _flatten(per: dict, n_frames: int, min_area_frac: float, prompt: str, src: str) -> list[dict]:
    ids = sorted({int(i) for f in per.values() for i in f["obj_ids"]})
    tracks = []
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
            tracks.append(dict(prompt=prompt, obj_id=f"{src}{oid}", area=area, prob=prob, tracker_prob=tprob,
                               box=box, masks=masks, link_score=np.ones(n_frames, np.float32)))
    return tracks


def to_tracks(per_prompt: dict, n_frames: int, min_area_frac: float) -> list[dict]:
    """Raw tracks per (prompt, pass, obj_id). Linking across IDs and passes is done in linking.link_tracks.

    c_trk per frame = tracker score when exposed, else the (constant) detection score.
    Accepts both the new {"main", "redetect"} layout and the old {frame: dets} layout.
    """
    tracks = []
    for text, per in per_prompt.items():
        if text.startswith("_"):
            continue
        if "main" in per:
            tracks += _flatten(per["main"], n_frames, min_area_frac, text, "m")
            for i, r in enumerate(per.get("redetect", [])):
                tracks += _flatten(r, n_frames, min_area_frac, text, f"r{i}_")
        else:
            tracks += _flatten(per, n_frames, min_area_frac, text, "m")
    for tr in tracks:
        tr["c_trk"] = np.where(np.isfinite(tr["tracker_prob"]), tr["tracker_prob"], tr["prob"]).astype(np.float32)
    return tracks
