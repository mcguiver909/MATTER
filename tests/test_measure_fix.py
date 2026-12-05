"""Measurement fixes after the pilot (docs/MEASURE_FIX_PLAN.md): F1 depth scale + common mode, F2 container
assignment / duplicate merge, F2-b missing liquid mask, F3 frame border, F4 hidden container top."""
import numpy as np
from matter.measure.scale import bg_depth_ratio, smooth_log, frame_scale_series, common_mode_frames
from matter.measure.guards import (touches_border, merge_duplicate_containers, assign_container, box_fill,
                                   mask_height)
from matter.measure.rigid import rigid_quantity
from matter.pipeline import measure, _propagate
from test_pipeline_smoke import fake_P, frame_entry, m, CFG, T, h

ROW = dict(video_id="fix", caption="Water is poured from the kettle into the cup on the table.")


# ------------------------------------------------------------------ F1
def test_bg_depth_ratio_recovers_drift_and_rejects_moving_background():
    rng = np.random.default_rng(0)
    z = rng.uniform(1, 4, 300)
    r = bg_depth_ratio(z, z * 1.3)
    assert r["ok"] and abs(r["s"] - 1.3) < 1e-6
    r = bg_depth_ratio(z, z * rng.uniform(0.5, 2.0, 300))          # background itself changed
    assert not r["ok"]
    assert not bg_depth_ratio(z[:10], z[:10])["ok"]                  # too few points


def test_smooth_log_suppresses_single_frame_spike():
    s = np.array([1.0, 1.0, 1.6, 1.0, 1.0])
    assert abs(smooth_log(s, 3)[2] - 1.0) < 1e-9


def test_frame_scale_series_still_camera_textureless():
    """Flat textureless background (constant depth) and zero flow: the same pixels are compared, so the
    drift of frame 2 (x1.3) is recovered without any correspondences."""
    G = (30, 40)
    pts = []
    for s in (1.0, 1.0, 1.3, 1.0):
        p = np.zeros(G + (3,), np.float32)
        p[..., 2] = 2.0 * s
        pts.append(p)
    valid = [np.ones(G, bool)] * 4
    union = [np.zeros(G, bool)] * 4
    yy, xx = np.mgrid[0:G[0]:2, 0:G[1]:2]
    bg = np.stack([yy.ravel(), xx.ravel()], 1)
    flows = [np.zeros(G + (2,), np.float16)] * 3
    out = frame_scale_series(pts, valid, union, bg, _propagate, flows, win=1)
    assert out["static"].all() and out["ok"].all()
    assert np.allclose(out["s"], [1.0, 1.0, 1.3, 1.0], atol=1e-3)


def test_rigid_quantity_with_scale_override():
    rng = np.random.default_rng(3)
    ob = rng.normal(size=(150, 3)) * 0.3
    r = rigid_quantity(None, None, ob, ob * 1.3, rng=rng, s_bg_override=1.3)
    assert r["valid"] and abs(r["q"] - 1) < 1e-3 and r["bg_source"] == "depth_ratio"
    assert not rigid_quantity(None, None, ob, ob, rng=rng, s_bg_override=np.nan)["valid"]


def test_common_mode_flags_only_joint_scaling():
    la = np.log(np.array([[1.0, 1.6, 1.0, 1.6],
                          [1.0, 1.6, 1.0, 1.0],
                          [1.0, 1.62, 1.0, np.nan]])) / 3
    cm = common_mode_frames(la, dev=0.10, spread=0.05, min_objs=2)
    # frame 1: all three x1.6 together -> camera / depth; frame 3: only one object changed -> kept
    assert cm.tolist() == [False, True, False, False]
    assert not common_mode_frames(la[:1], min_objs=2).any()          # a single object is never common-mode


# ------------------------------------------------------------------ guards
def test_touches_border_and_box():
    a = np.zeros((10, 10), bool)
    a[3:6, 3:6] = True
    assert not touches_border(a, 1)
    a[0, 4] = True
    assert touches_border(a, 1)
    assert box_fill(a).sum() == 6 * 3 and mask_height(a) == 6


def test_merge_duplicates_and_assign_container():
    cup = {t: m(18, 29, 12, 24) for t in range(5)}
    cup_dup = {t: m(18, 29, 12, 23) for t in range(5)}                # same cup, second track
    bowl = {t: m(2, 8, 2, 10) for t in range(5)}
    rep = merge_duplicate_containers({0: cup, 1: cup_dup, 2: bowl})
    assert rep[0] == rep[1] and rep[2] == 2
    water = {t: m(24, 29, 13, 23) for t in range(5)}
    assert assign_container(water, {0: cup, 2: bowl})[0] == 0
    puddle = {t: m(0, 2, 30, 38) for t in range(5)}
    assert assign_container(puddle, {0: cup, 2: bowl})[0] is None   # surface liquid


# ------------------------------------------------------------------ end to end (stage B on synthetic perception)
def _water(out):
    return {o.obj.split("#")[0]: o for o in out["objs"]}["water"]


def test_missing_liquid_mask_is_unknown_not_empty():
    """F2-b: water seen in the cup, then its mask drops out for a few frames -> those samples are Unknown,
    never a level of 0 (which would read as the water vanishing)."""
    P = fake_P(False)
    for t in range(40, 60):
        P["sam"]["water"].pop(t, None)
    out = measure(ROW, P, CFG)
    wq = _water(out)
    gap = (wq.t >= 40 / 30) & (wq.t < 60 / 30)
    assert gap.any() and np.all(~np.isfinite(wq.q[gap]))
    assert np.nanmin(wq.q) > 0.05
    assert out["stats"]["level_reasons"]["liquid_missing"] >= 1


def test_empty_cup_before_liquid_appears_is_valid():
    """Before any liquid is seen, an empty cup is a real level of 0 (e.g. before pouring)."""
    P = fake_P(True)
    for t in range(0, 30):
        P["sam"]["water"].pop(t, None)
    out = measure(ROW, P, CFG)
    lr = out["stats"]["level_reasons"]
    assert lr["empty"] == 0 or lr["liquid_missing"] == 0             # early frames are not called "missing"
    assert lr["liquid_missing"] == 0


def test_duplicate_cup_tracks_are_merged_and_level_measured():
    """F2: the same cup tracked twice used to count as an object inserted in the cup (level never read)."""
    P = fake_P(True)
    for t in range(T):
        P["sam"]["cup"][t] = frame_entry([m(18, 29, 12, 24), m(18, 29, 12, 23)])
    out = measure(ROW, P, CFG)
    assert out["stats"]["containers_merged"] >= 1
    wq = _water(out)
    q = wq.q[np.isfinite(wq.q)]
    assert len(q) >= 0.8 * len(wq.q) and q[-1] > q[0] + 0.3


def test_container_at_frame_border_gives_unknown_level():
    """F3: a cup cut by the frame border has a wrong height -> no level."""
    P = fake_P(True)
    for t in range(T):
        P["sam"]["cup"][t] = frame_entry([m(18, h, 12, 24)])           # bottom touches the border
        P["sam"]["water"][t] = frame_entry([m(24, h, 12, 24)])
    out = measure(ROW, P, CFG)
    assert not np.isfinite(_water(out).q).any()
    assert out["stats"]["level_reasons"]["edge"] > 0


def test_hidden_container_top_gives_unknown_level():
    """F4: in some frames the cup's top is hidden (mask shorter) -> those samples Unknown, others measured."""
    P = fake_P(False)
    for t in range(45, 60):
        P["sam"]["cup"][t] = frame_entry([m(24, 29, 12, 24)])         # only the lower half visible
    out = measure(ROW, P, CFG)
    wq = _water(out)
    hid = (wq.t >= 45 / 30) & (wq.t < 60 / 30)
    assert hid.any() and np.all(~np.isfinite(wq.q[hid]))
    assert np.isfinite(wq.q[~hid]).sum() > 0
    assert out["stats"]["level_reasons"]["truncated"] >= 1


def test_new_stats_present():
    out = measure(ROW, fake_P(True), CFG)
    for k in ("common_mode_ratio", "scale_fallback_used", "edge_excluded_rigid", "level_reasons", "containers_merged"):
        assert k in out["stats"]


# ------------------------------------------------------------------ F4: V6 before / after windows
def test_v6_change_uses_levels_before_and_after_a_hidden_pour():
    """Container hidden for the whole pour (levels Unknown in [1.0, 3.0]): the old nearest-sample change was
    NaN (no V6 decision); the windowed change compares the level just before and just after."""
    from matter.engine.series import ObjSeries, Rel
    from matter.engine.core import rel_delta, norm_delta
    t = np.arange(0, 4.0, 0.25)
    q = np.where(t < 1.0, 0.30, 0.30).astype(np.float32)
    q[(t >= 0.9) & (t <= 3.1)] = np.nan                                # hidden during the pour
    s = ObjSeries("v", "water#1", "liquid", t, q, np.ones_like(q), np.ones(len(t), bool), np.ones_like(q),
                  np.ones_like(q))
    rel = Rel("pour", +1, 1.0, 3.0, 0.9)
    assert not np.isfinite(norm_delta(s, 1.0, 3.0, 2.0, None, "level"))
    d = rel_delta(s, rel, CFG, "level")
    assert np.isfinite(d) and abs(d) < 1e-6                            # poured, level unchanged -> V6 decidable
    q2 = q.copy()
    q2[t > 3.1] = 0.70
    s2 = ObjSeries("v", "water#1", "liquid", t, q2, np.ones_like(q), np.ones(len(t), bool), np.ones_like(q),
                   np.ones_like(q))
    assert abs(rel_delta(s2, rel, CFG, "level") - 0.40) < 1e-6
    q3 = np.full_like(q, np.nan)
    s3 = ObjSeries("v", "water#1", "liquid", t, q3, np.ones_like(q), np.ones(len(t), bool), np.ones_like(q),
                   np.ones_like(q))
    assert not np.isfinite(rel_delta(s3, rel, CFG, "level"))            # nothing measured -> Unknown


# ------------------------------------------------------------------ F5: pour detection
def test_pour_stream_touching_source_liquid_counts():
    """The stream leaves the liquid of a tilted vessel, not the vessel mask itself (pilot e7b03a57)."""
    from matter.measure.interaction import detect_pour
    from test_pipeline_smoke import kettle
    n = 30
    src = {t: kettle() for t in range(n)}
    dst = {t: m(18, 29, 12, 24) for t in range(n)}
    liquid_src = {t: m(11, 13, 18, 22) for t in range(n)}
    stream = {t: m(13, 19, 19, 21) for t in range(n)}
    base = detect_pour(stream, {0: src, 1: dst}, n, 30.0)
    assert not base                                                      # old rule: stream misses the vessel
    rels = detect_pour(stream, {0: src, 1: dst}, n, 30.0, contents={0: liquid_src})
    assert len(rels) == 1 and rels[0].src == 0 and rels[0].dst == 1


def test_pour_with_unknown_source_tilt_is_weak():
    """A round source mask has no reliable axis: accepted, but with low confidence (V6 stays Unknown)."""
    from matter.measure.interaction import detect_pour
    n = 30
    src = {t: m(2, 8, 10, 16) for t in range(n)}                       # square -> tilt unknown
    dst = {t: m(18, 29, 8, 24) for t in range(n)}
    stream = {t: m(8, 19, 12, 14) for t in range(n)}
    rels = detect_pour(stream, {0: src, 1: dst}, n, 30.0)
    assert len(rels) == 1 and rels[0].c <= 0.5 + 1e-9
    wide = {t: m(4, 8, 4, 22) for t in range(n)}                         # upright wide bowl: tilt 0 -> no pour
    stream2 = {t: m(8, 19, 12, 14) for t in range(n)}
    assert not detect_pour(stream2, {0: wide, 1: dst}, n, 30.0)


def test_pour_miss_reason_recorded():
    P = fake_P(True)
    for t in list(P["sam"]["stream of liquid"]):
        P["sam"]["stream of liquid"].pop(t)
    P["sam"].pop("stream of liquid")
    P["flows"] = []
    out = measure(ROW, P, CFG)
    assert out["stats"]["pour_miss"] in ("no_stream_track", "containers_lt2", "stream_touches_lt2", "tilt_or_short")
    assert measure(ROW, fake_P(True), CFG)["stats"]["pour_miss"] is None   # pour found -> nothing to report


# ------------------------------------------------------------------ F6 / F7
def test_generic_prompt_not_audited_and_coverage():
    from matter.perception.prompts import GENERIC
    assert {"collection", "pair", "item"} <= GENERIC
    P = fake_P(True)
    P["sam"]["collection"] = {t: frame_entry([m(0, 6, 30, 38)]) for t in range(T)}
    out = measure(ROW, P, CFG)
    assert not any(o.obj.startswith("collection") for o in out["objs"])
    assert out["stats"]["generic_excluded"] == ["collection"]
    assert out["stats"]["caption_noun_coverage"] == 1.0
    P2 = fake_P(True)
    P2["sam"].pop("cup")
    assert measure(ROW, P2, CFG)["stats"]["caption_noun_coverage"] < 1.0


def test_container_zoom_is_not_truncation():
    """Camera moving closer: the cup grows in the image (height and width together) -> still measured."""
    P = fake_P(False)
    for t in range(45, 60):
        P["sam"]["cup"][t] = frame_entry([m(15, 29, 10, 26)])         # x1.3 in both directions (14 x 16)
        P["sam"]["water"][t] = frame_entry([m(24, 29, 10, 26)])
    out = measure(ROW, P, CFG)
    wq = _water(out)
    zoom = (wq.t >= 45 / 30) & (wq.t < 60 / 30)
    assert np.isfinite(wq.q[zoom]).all()
    assert out["stats"]["level_reasons"]["truncated"] == 0
