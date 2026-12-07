"""12/07 M2 (observability) and M3 (depth occlusion) for the container level, switches default off."""
import numpy as np
from matter.config import load_config
from matter.measure.guards import in_front, is_support, surface_band_hit, column_fill, view_axis_angle
from matter.pipeline import measure
from test_pipeline_smoke import fake_P, frame_entry, m, kettle, T

ROW = dict(video_id="obs", caption="Water is poured from the kettle into the cup on the table.")


def _box(y0, y1, x0, x1, shape=(40, 40)):
    a = np.zeros(shape, bool)
    a[y0:y1, x0:x1] = True
    return a


def _pts(shape=(40, 40), z=2.0):
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32)
    return np.dstack([xx / shape[1] - 0.5, yy / shape[0] - 0.5, np.full(shape, z, np.float32)])


def test_in_front_uses_depth_and_falls_back_to_occluded():
    cup, occ = _box(10, 30, 10, 30), _box(15, 25, 15, 25)
    p = _pts()
    assert not in_front(occ, cup, p, None)                 # same depth: not in front (e.g. behind the rim)
    p[15:25, 15:25, 2] = 1.5
    assert in_front(occ, cup, p, None)                     # clearly closer
    p[15:25, 15:25, 2] = 2.5
    assert not in_front(occ, cup, p, None)                 # behind
    assert in_front(occ, cup, None, None)                  # no depth: conservative


def test_support_surface_and_hand_band():
    cup = _box(10, 30, 10, 30)
    assert is_support("plate", _box(26, 34, 5, 35) & cup, 10, 29)
    assert not is_support("plate", _box(12, 34, 5, 35) & cup, 10, 29)
    assert not is_support("hand", _box(26, 34, 5, 35) & cup, 10, 29)
    hand_low = _box(24, 30, 10, 30)
    assert not surface_band_hit(hand_low, cup, 15, 2, 5) and surface_band_hit(_box(13, 18, 10, 30), cup, 15, 2, 5)


def test_column_fill_and_view_angle():
    cup = _box(10, 30, 10, 30)
    assert column_fill(_box(15, 30, 10, 30), cup, 15, 29) == 1.0
    assert column_fill(_box(15, 17, 10, 30), cup, 15, 29) < 0.2         # a thin streak, no column
    side = view_axis_angle(cup, _pts(), None, 10, 29)
    assert side > 70
    p = _pts()
    p[..., 2] = 2.0 + (np.arange(40)[:, None] - 20) * 0.2                # rim much further away than the bottom
    p[..., 1] = 0.0
    assert view_axis_angle(cup, p, None, 10, 29) < 40


def _cfg(*o):
    return load_config(overrides=list(o))


def _water(out):
    return {o.obj.split("#")[0]: o for o in out["objs"]}["water"]


def _kettle_over_cup(closer: bool):
    P = fake_P(False)
    for t in range(0, 25):
        P["sam"]["kettle"][t] = frame_entry([kettle() | m(20, 28, 14, 22)])
    if closer:
        pts = []
        for i, p in enumerate(P["points"]):
            p = p.copy()
            if P["frame_idx"][i] < 25:
                p[80:112, 56:88, 2] = 1.0
            pts.append(p)
        P["points"] = pts
    return P


def test_depth_occlusion_switch():
    early = lambda o: o.t < 20 / 30
    base = _water(measure(ROW, _kettle_over_cup(False), _cfg()))
    assert np.all(~np.isfinite(base.q[early(base)]))                     # old rule: any overlap -> occluded
    on = _water(measure(ROW, _kettle_over_cup(False), _cfg("measure.occlusion_depth=true")))
    assert np.all(np.isfinite(on.q[early(on)]))                          # same depth -> not an occluder
    closer = _water(measure(ROW, _kettle_over_cup(True), _cfg("measure.occlusion_depth=true")))
    assert np.all(~np.isfinite(closer.q[early(closer)]))                 # in front -> occluded


def test_observability_keeps_a_plain_side_view():
    a = _water(measure(ROW, fake_P(True), _cfg()))
    b = _water(measure(ROW, fake_P(True), _cfg("measure.observability=true")))
    assert np.isfinite(b.q).sum() == np.isfinite(a.q).sum() > 0
    shallow = _water(measure(ROW, fake_P(True), _cfg("measure.observability=true", "measure.obs_shallow_ratio=2.0")))
    assert np.isfinite(shallow.q).sum() == 0
