"""v2geo (prereg §20): the geometry check reads signs of normalised depth and the object's own flow."""
import numpy as np
from matter.measure.existence import Transition
from matter.measure.geo_check import geo_check, check_transition, NONOBJECT

H, W, FPS, T = 60, 80, 8.0, 40
S = np.arange(0, T, 2)
BOX = (slice(20, 30), slice(30, 40))


def scene(after_z=2.0, obj_flow=(0.0, 0.0), vanish_at=19):
    pts, val, flows = [], [], []
    for t in S:
        z = np.full((H, W), 2.0, np.float32)
        if t <= vanish_at:
            z[BOX] = 1.5
        else:
            z[BOX] = after_z
        p = np.zeros((H, W, 3), np.float32)
        p[..., 2] = z
        pts.append(p)
        val.append(np.ones((H, W), bool))
    for _ in S[:-1]:
        f = np.zeros((H, W, 2), np.float32)
        f[BOX] = obj_flow
        flows.append(f)

    def own(tn):
        if tn > vanish_at:
            return None
        m = np.zeros((H, W), bool)
        m[BOX] = True
        return m
    return pts, val, flows, own


def run(after_z=2.0, obj_flow=(0.0, 0.0)):
    pts, val, flows, own = scene(after_z, obj_flow)
    d = Transition("vanish", 19, None, False, True, 1.0, "ok")
    out, rec = geo_check([d], FPS, T, 1.0, own, S, pts, val, flows, lambda i: np.zeros((H, W), bool), (H, W), {})
    return out[0], rec


def test_revealed_background_keeps_full_confidence():
    d, rec = run(after_z=2.0)
    assert d.verified and d.c_meas == 1.0 and rec[0][2] == "revealed" and rec[0][3] > 0.2


def test_untracked_occluder_in_front_is_held():
    d, rec = run(after_z=1.0)
    assert not d.verified and d.reason.endswith("geo:occluded_depth")


def test_flat_surface_lowers_confidence():
    d, rec = run(after_z=1.5)
    assert d.verified and rec[0][2] == "flat" and d.c_meas < 1.0


def test_object_moving_out_of_frame_is_held():
    d, rec = run(after_z=2.0, obj_flow=(60.0, 0.0))       # 60 px per geometry step to the right
    assert not d.verified and d.reason.endswith("geo:flow_exit")


def test_depth_scale_drift_cancels():
    pts, val, flows, own = scene(after_z=2.0)
    for i, t in enumerate(S):                               # every frame's depth scaled differently
        pts[i] = pts[i] * (1.0 + 0.3 * (i % 3))
    oc, rel = check_transition(None, "vanish", 19, 28, own, S, pts, val, flows,
                               lambda i: np.zeros((H, W), bool), (H, W), FPS, {})
    assert oc == "revealed" and abs(rel - (2.0 / 1.5 - 1)) < 1e-3


def test_unverified_pass_through_and_nonobject_words():
    pts, val, flows, own = scene()
    d = Transition("vanish", 19, None, False, False, 1.0, "occluded")
    out, rec = geo_check([d], FPS, T, 1.0, own, S, pts, val, flows, lambda i: np.zeros((H, W), bool), (H, W), {})
    assert out[0] is d and rec == []
    assert {"each", "circle"} <= NONOBJECT and "ball" not in NONOBJECT


def test_measure_runs_with_v2geo_and_only_tightens_v1b():
    """Stage B end to end on the pipeline smoke fixture: v2geo never adds a verified candidate that v1b lacks."""
    from matter.config import load_config
    from matter.pipeline import measure
    from test_pipeline_smoke import fake_P
    row = dict(video_id="g", caption="Water is poured from the kettle into the cup on the table.")
    out = {}
    for mode in ("v1b", "v2geo"):
        o = measure(row, fake_P(True), load_config(overrides=[f"measure.existence_check={mode}"]))
        out[mode] = {(x.obj, d.kind, round(d.t, 3)) for x in o["objs"] for d in x.disc if d.verified}
        assert o["objs"]
    assert out["v2geo"] <= out["v1b"]
