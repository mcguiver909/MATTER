import numpy as np
from matter.context import candidates_and_context, cause_label, match_gt, step_table, FEATURES, STEP_FEATURES

H, W, T, FPS = 30, 40, 40, 8.0


def _track(prompt, oid, boxes):
    """boxes: {t: (x, y, w, h) normalised} -> track dict like sam3_tracker.to_tracks + linking."""
    area = np.zeros(T, np.float32)
    box = np.full((T, 4), np.nan, np.float32)
    masks = {}
    for t, (x, y, w, h) in boxes.items():
        m = np.zeros((H, W), bool)
        m[int(y * H):int((y + h) * H), int(x * W):int((x + w) * W)] = True
        masks[t], area[t], box[t] = m, m.mean(), (x, y, w, h)
    return dict(prompt=prompt, obj_id=oid, area=area, box=box, masks=masks, link_score=np.ones(T, np.float32),
                c_trk=np.ones(T, np.float32), prob=np.ones(T, np.float32), tracker_prob=np.ones(T, np.float32))


def synthetic_raw():
    bowl = _track("bowl", "m0", {t: (0.4, 0.4, 0.2, 0.2) for t in range(0, 20)})            # vanishes at 20
    hand = _track("hand", "m0", {**{t: (0.0 + 0.02 * t, 0.4, 0.2, 0.2) for t in range(0, 18)},   # approaches
                                 **{t: (0.4, 0.4, 0.25, 0.25) for t in range(18, 25)},          # covers bowl
                                 **{t: (0.7, 0.4, 0.2, 0.2) for t in range(25, T)}})            # leaves
    knife = _track("knife", "m0", {t: (0.05, 0.05, 0.1, 0.1) for t in range(T)})
    bowl2 = _track("bowl", "m1", {t: (0.75, 0.75, 0.15, 0.15) for t in range(30, T)})           # appears at 30
    cup = _track("cup", "m0", {t: (0.6, 0.1, 0.1, 0.1) for t in range(0, 10)})                 # ends at 10, open
    G = (H // 2 * 1, W // 2 * 1)
    S_idx = np.arange(0, T, 2)
    pts = [np.zeros((H, W, 3), np.float16) + np.float16(2.0) for _ in S_idx]
    for i, t in enumerate(S_idx):
        if 18 <= t < 25:                                       # hand nearer than bowl depth 2.0
            pts[i][int(0.4 * H):int(0.65 * H), int(0.4 * W):int(0.65 * W), 2] = 1.0
    valid = [np.ones((H, W), bool) for _ in S_idx]
    flows = [np.zeros((H, W, 2), np.float16) for _ in range(len(S_idx) - 1)]
    for i, t in enumerate(S_idx[:-1]):
        if t < 20:                                                 # hand region flows right (+x) toward the bowl
            x0 = 0.0 + 0.02 * t if t < 18 else 0.4
            flows[i][int(0.4 * H):int(0.65 * H), int(x0 * W):int((x0 + 0.25) * W), 0] = 0.04 * W
    recheck = {("m0", "vanish", 20): 0.1, ("m1", "appear", 30): 0.05, ("m0", "vanish", 10): 0.9}
    return dict(fps=FPS, n_native=T, tracks=[bowl, hand, knife, bowl2, cup], frame_idx=S_idx, points=pts,
                valid=valid, flows=flows, geo_shape=(H, W), recheck=recheck, frames_shape=(H * 4, W * 4))


CFG = {"measure": {"min_object_area": 0.001, "geo_front_margin": 0.03, "geo_max_gap": 6}}


def test_candidates_kinds_and_context():
    P = synthetic_raw()
    C = candidates_and_context(P, CFG)
    kinds = {(c["prompt"], c["obj_id"], c["kind"]) for c in C}
    assert ("bowl", "m0", "D") in kinds and ("bowl", "m0", "R") in kinds and ("bowl", "m1", "A") in kinds
    assert ("cup", "m0", "D") in kinds
    assert not any(c["prompt"] == "hand" for c in C)             # explainers never judged
    d = next(c for c in C if c["prompt"] == "bowl" and c["kind"] == "D")
    assert d["t"] == 20 / FPS and d["ov_hand_at"] > 0.5 and d["ov_at"] > 0.5
    assert d["occ3d_front"] == 1.0 and d["depth_missing"] == 0.0 and d["occluder_approach"] > 0
    assert d["returns_post"] == 0.0 and d["reseg_max"] == 0.1 and d["reseg_missing"] == 0.0
    assert d["same_noun_start_post"] == 0.0                          # bowl#m1 starts at 30 > 20 + 8
    assert d["flow_missing"] == 0.0 and d["rel_flow_occ"] > 0          # hand (occluder) flows toward the bowl
    r = next(c for c in C if c["prompt"] == "bowl" and c["kind"] == "R")
    assert r["t"] == 25 / FPS and r["t_c"] == 33 / FPS and r["free_post"] > 0.9 and r["hand_leaves_post"] == 0.0
    a = next(c for c in C if c["kind"] == "A")
    assert a["t"] == 30 / FPS and a["reseg_max"] == 0.05
    cup = next(c for c in C if c["prompt"] == "cup")
    assert cup["ov_at"] == 0.0 and cup["reseg_max"] == 0.9 and cause_label(cup) == "tracker_miss"
    assert cause_label(d) in ("occlusion_noreturn", "occlusion_return")
    for c in C:
        assert all(k in c for k in FEATURES)
        assert all(np.isfinite(c[k]) for k in FEATURES)


def test_match_gt_and_steps():
    P = synthetic_raw()
    C = candidates_and_context(P, CFG)
    gts = [(2.5, 2.5, frozenset({"V1"}), frozenset({"bowl"})), (3.75, 3.75, frozenset({"V2"}), frozenset({"bowl"}))]
    labs = dict(zip([(c["prompt"], c["kind"]) for c in C], match_gt(C, gts, {})))
    assert labs[("bowl", "D")] == "violation" and labs[("bowl", "A")] == "violation"
    assert labs[("cup", "D")] == "normal"
    S = step_table(P, CFG)
    assert S.shape[1] == 4 + len(STEP_FEATURES) and (S[:, 2] >= 0).all()
    assert ((S[:, 2] == 1) & (S[:, 3] == 0)).sum() >= 2            # bowl and cup vanish steps present
