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


def test_no_liquid_mask_is_unknown_even_before_liquid_appears():
    """v3 (12/06): a missing liquid mask is never read as an empty container (SAM may simply have missed it)."""
    P = fake_P(True)
    for t in range(0, 30):
        P["sam"]["water"].pop(t, None)
    out = measure(ROW, P, CFG)
    wq = _water(out)
    early = wq.t < 1.0
    assert early.any() and np.all(~np.isfinite(wq.q[early]))
    assert out["stats"]["level_reasons"]["empty"] == 0 and out["stats"]["level_reasons"]["liquid_missing"] >= 1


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


def test_container_rim_cut_gives_unknown_level():
    """Rim (top) cut by the frame border: no level at all."""
    P = fake_P(True)
    for t in range(T):
        P["sam"]["cup"][t] = frame_entry([m(0, 29, 12, 24)])
        P["sam"]["water"][t] = frame_entry([m(20, 29, 12, 24)])
    out = measure(ROW, P, CFG)
    assert not np.isfinite(_water(out).q).any()
    assert out["stats"]["level_reasons"]["edge"] > 0


def test_container_bottom_cut_measures_direction_from_rim():
    """Bottom cut by the frame border, rim and surface visible: the level is read from the rim-to-surface
    distance (direction kept); the water rising is still seen as a rise."""
    P = fake_P(False)
    for t in range(T):
        top = 26 - int(10 * t / (T - 1))                               # surface rises
        P["sam"]["cup"][t] = frame_entry([m(14, h, 12, 24)])           # bottom cut
        P["sam"]["water"][t] = frame_entry([m(top, h, 12, 24)])
    out = measure(ROW, P, CFG)
    q = _water(out).q
    f = np.isfinite(q)
    assert f.sum() >= 0.8 * len(q)
    assert np.all(np.diff(q[f]) >= -1e-6) and q[f][-1] > q[f][0] + 0.2
    assert out["stats"]["level_reasons"]["rel"] > 0 and out["stats"]["level_rel_only"] == 1


def test_bottom_cut_frames_use_aspect_from_full_frames():
    """Some frames fully visible, some bottom-cut: the cut frames are scaled with the container's usual
    height/width, so a constant level reads about the same in both."""
    P = fake_P(False)
    for t in range(45, 60):                                # cup and water shifted down 1 row: bottom cut
        P["sam"]["cup"][t] = frame_entry([m(19, h, 12, 24)])
        P["sam"]["water"][t] = frame_entry([m(28, h, 12, 24)])
    out = measure(ROW, P, CFG)
    wq = _water(out)
    cut = (wq.t >= 45 / 30) & (wq.t < 60 / 30)
    assert np.isfinite(wq.q[cut]).all() and np.isfinite(wq.q[~cut]).any()
    assert abs(np.nanmedian(wq.q[cut]) - np.nanmedian(wq.q[~cut])) < 0.12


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


# ------------------------------------------------------------------ v3 rules (12/06)
def test_short_container_gap_filled_long_gap_unknown():
    P = fake_P(False)
    for t in range(40, 52):                                            # 0.4 s gap
        P["sam"]["cup"].pop(t, None)
    out = measure(ROW, P, CFG)
    wq = _water(out)
    gap = (wq.t >= 40 / 30) & (wq.t < 52 / 30)
    assert np.isfinite(wq.q[gap]).all() and out["stats"]["container_gap_filled"] > 0
    P = fake_P(False)
    for t in range(15, 75):                                            # 2 s gap
        P["sam"]["cup"].pop(t, None)
    wq = _water(measure(ROW, P, CFG))
    gap = (wq.t >= 0.6) & (wq.t < 2.4)
    assert np.all(~np.isfinite(wq.q[gap]))


def test_looking_down_into_container_uses_surface_area():
    """The liquid ends far above the container bottom (we look down at its surface): rows say nothing about
    the level, so the series becomes the 3D surface area (sudden change only)."""
    P = fake_P(False)
    for t in range(T):
        P["sam"]["cup"][t] = frame_entry([m(8, 29, 6, 30)])
        P["sam"]["water"][t] = frame_entry([m(10, 18, 10, 26)])
    out = measure(ROW, P, CFG)
    w = _water(out)
    assert w.material == "liquid_surface" and np.isfinite(w.q).sum() >= 0.8 * len(w.q)
    assert out["stats"]["level_reasons"]["topdown"] > 0


def test_object_dropped_in_liquid_is_measured_with_insert_relation():
    P = fake_P(False)
    P["sam"]["ice cube"] = {t: frame_entry([m(25, 28, 15, 18)]) for t in range(30, 60)}
    out = measure(ROW, P, CFG)
    w = _water(out)
    inside = (w.t >= 1.0) & (w.t < 2.0)
    assert np.isfinite(w.q[inside]).all()
    assert any(r.kind == "insert" for r in w.rels)
    assert out["stats"]["level_reasons"]["inserted"] == 0


def test_guard_helpers_v3():
    from matter.measure.guards import fill_mask_gaps, solidity, rim_width
    a = np.zeros((20, 20), bool)
    a[5:15, 5:15] = True
    filled, f = fill_mask_gaps({0: a, 10: a}, [3, 5], max_gap=8)
    assert f == {3, 5}
    filled, f = fill_mask_gaps({0: a, 10: np.roll(a, 8, 1)}, [5], max_gap=8)
    assert f == set()                                                  # container moved -> not filled
    notch = a.copy()
    notch[10:15, 5:10] = False
    assert solidity(a) > 0.95 and solidity(notch) < 0.92
    assert rim_width(a, 5, 10) == 10


def _pour_ctx_liquid(q=None, T=3.0, dt=0.25):
    from matter.engine.series import ObjSeries, Rel
    t = np.arange(0, T, dt)
    q = np.full(len(t), 0.5, np.float32) if q is None else np.asarray(q, np.float32)
    one = np.ones_like(q)
    return ObjSeries("v", "water#1", "liquid", t, q, one, np.ones(len(t), bool), one, one,
                     rels=[Rel("pour_ctx", 0, 0.0, T, 1.0)])


def test_insert_widens_admissible_change_both_ways():
    from matter.engine.core import Thresholds, admissible
    from matter.engine.series import Rel
    s = _pour_ctx_liquid()
    s.rels = [Rel("insert", 0, 0.0, 3.0, 1.0)]
    th = Thresholds(theta={("liquid", "level", 1.0): 0.05}, kappa={("liquid", "level", "insert"): 0.1})
    l, u = admissible(th, s, 0.0, 1.0, True, "level")
    assert l < -0.05 and u > 0.05
    assert admissible(th, s, 0.0, 1.0, False, "level") == (-0.05, 0.05)


def test_pour_ctx_short_window_uses_theta_pour_without_basic_theta():
    """Calibration review (12/06, @자연 item ①-1): container liquids have no basic θ (2 CN scenes); inside pour_ctx
    the pouring-video θ_pour must be used anyway (R-full), with no κ involved."""
    from matter.engine.core import Thresholds, admissible
    s = _pour_ctx_liquid()
    th = Thresholds(theta={("liquid", "level", 0.5, "pour_ctx"): 0.08})          # no basic θ, no κ
    assert admissible(th, s, 0.0, 0.5, True, "level") == (-0.08, 0.08)
    assert admissible(th, s, 0.0, 0.5, False, "level") is None                   # R-mat: no relations -> basic θ


def test_pour_ctx_long_window_is_not_checked():
    """Item ①-2: gradual change inside pour_ctx is admissible -> W_g windows are None (V3 / V4 not checked), also
    when a basic θ for W_g exists; checkable() therefore drops V3 / V4 for this series."""
    from matter.engine.core import Thresholds, admissible, checkable, detect
    q = np.linspace(0.2, 0.8, 12)                                                # steady rise: pouring
    s = _pour_ctx_liquid(q)
    th = Thresholds(theta={("liquid", "level", 0.5, "pour_ctx"): 0.2, ("liquid", "level", 1.5): 0.01},
                    slope={("liquid", "level"): 0.01})
    assert admissible(th, s, 0.0, 1.5, True, "level") is None
    assert not ({"V3", "V4"} & checkable(s, th, CFG, True, True, "level"))
    ev, _ = detect(s, th, CFG, use_relations=True, use_v6=False)
    assert not [e for e in ev if e.pattern in ("V3", "V4")]


def test_pour_ctx_sudden_drop_is_flagged_with_theta_pour():
    """A sudden halving inside pour_ctx exceeds θ_pour -> V1 (12/06: only sudden changes remain candidates)."""
    from matter.engine.core import Thresholds, detect
    q = np.r_[np.full(6, 0.6), np.full(6, 0.3)]
    s = _pour_ctx_liquid(q)
    th = Thresholds(theta={("liquid", "level", 0.5, "pour_ctx"): 0.08})
    ev, _ = detect(s, th, CFG, use_relations=True, use_v6=False)
    assert any(e.pattern == "V1" for e in ev)


def test_q1_filter_uses_theta_pour_inside_pour_ctx():
    """Item ①-3: the Q1 noise filter reads θ through the same lookup, so it is active for pour_ctx liquids."""
    from matter.engine.core import Thresholds, q1_filter
    q = 0.5 + 0.01 * np.array([1, -1] * 6)                                       # small oscillation
    s = _pour_ctx_liquid(q)
    th = Thresholds(theta={("liquid", "level", 0.5, "pour_ctx"): 0.08})
    _, _, nseg = q1_filter(s, th, CFG, "level", use_relations=True)
    assert nseg > 0
    assert q1_filter(s, th, CFG, "level", use_relations=False)[2] == 0          # R-mat: no basic θ -> off


def test_calibration_builds_theta_pour_and_applies_scene_and_window_minimum():
    """Item ①-4 and ②: pour_ctx-only W_s windows feed θ_pour; θ needs both enough scenes and enough windows."""
    from matter.engine.calibrate import calibrate
    rng = np.random.default_rng(0)
    series, scene_of = [], {}
    for k in range(25):
        s = _pour_ctx_liquid(0.5 + 0.01 * rng.standard_normal(40), T=10.0)
        s.video_id = f"v{k}"
        scene_of[s.video_id] = f"sc{k}"
        series.append(s)
    cfg = {**CFG, "engine": {**CFG["engine"], "min_scenes_theta": 20, "min_windows_theta": 300}}
    th = calibrate(series, scene_of, cfg)
    key = ("liquid", "level", cfg["engine"]["windows"]["short"], "pour_ctx")
    assert key in th.theta and th.n_windows[("theta",) + key] >= 300
    assert ("liquid", "level", cfg["engine"]["windows"]["short"]) not in th.theta   # no basic θ from pour_ctx
    assert not any(k[2] == "pour_ctx" for k in th.kappa)                           # no κ path for pour_ctx
    th2 = calibrate(series[:19], scene_of, cfg)                                     # 19 scenes -> missing
    assert key not in th2.theta


# ------------------------------------------------------------------ code review fixes (2026-12-06, @자연)
def test_receiving_container_gets_no_pour_relation():
    """Review bug 1: the cup's own size series used to get 'pour +1' (Unknown during the pour); only its liquid
    does now; the source kettle's liquid keeps -1 and the kettle itself gets none (symmetric)."""
    from test_pipeline_smoke import fake_P as smoke_P
    out = measure(dict(video_id="rev1", caption=ROW["caption"]), smoke_P(True), CFG)
    names = {o.obj.split("#")[0]: o for o in out["objs"]}
    assert any(r["kind"] == "pour" for r in out["relations"])
    assert any(r.kind == "pour" and r.sign == +1 for r in names["water"].rels)
    assert not any(r.kind == "pour" for r in names["cup"].rels)


def test_tau_c_is_applied_to_windows_before_merging():
    """Code review (12/06, re-check): window a (Z 3.0, C 0.2) and b (Z 1.0, C 0.9) of one object merge.
    At τ_C = 0.3 only b may count: neither 'a borrows b's C' (old max-C) nor 'b is lost with a' (keep.C)."""
    from matter.engine.core import Event, merge, trusted, resolve, video_score
    a = Event("v", "cup#0", "rigid", "V1", 1.0, 1.5, 0.3, 3.0, 0.2, "continuous")
    b = Event("v", "cup#0", "rigid", "V1", 1.2, 1.7, 0.1, 1.0, 0.9, "continuous")
    (m_,) = merge([a, b], gap=0.5)
    assert len(m_.parts) == 2 and m_.Z == 3.0                       # display: strongest window
    (e,) = trusted([m_], 0.3)
    assert (e.Z, e.C, e.t, e.t_confirm) == (1.0, 0.9, 1.2, 1.7)
    assert [x.Z for x in trusted([m_], 0.1)] == [3.0]                 # both trusted -> strongest Z
    assert trusted([m_], 0.95) == [] and len(resolve([m_], 0.95)[1]) == 1
    assert video_score([m_], [0.2, 0.9], 0.3)[0] == 1.0


def test_untrusted_bridge_no_longer_joins_trusted_windows():
    """b and c are trusted but far apart; only the untrusted a between them made one event. At τ_C they split."""
    from matter.engine.core import Event, merge, trusted
    b = Event("v", "cup#0", "rigid", "V2", 0.0, 0.5, 0.1, 1.0, 0.9, "continuous")
    a = Event("v", "cup#0", "rigid", "V2", 0.6, 1.4, 0.3, 3.0, 0.1, "continuous")
    c = Event("v", "cup#0", "rigid", "V2", 1.5, 2.0, 0.1, 2.0, 0.8, "continuous")
    assert len(merge([a, b, c], gap=0.25)) == 1
    assert [(x.t, x.Z) for x in trusted(merge([a, b, c], gap=0.25), 0.5)] == [(0.0, 1.0), (1.5, 2.0)]


def test_resolve_equals_filter_then_merge_at_every_tau():
    """Property: trusted(merge(E), τ) == merge(E filtered at τ) for random overlapping windows and many τ."""
    from matter.engine.core import Event, merge, trusted
    rng = np.random.default_rng(0)
    key = lambda L: sorted((x.obj, x.pattern, round(x.t, 6), round(x.t_confirm, 6), x.Z, x.C) for x in L)
    for trial in range(200):
        E = []
        for k in range(int(rng.integers(1, 12))):
            t = float(rng.uniform(0, 5))
            Z = float(rng.choice([rng.uniform(0, 3), np.nan], p=[0.9, 0.1]))
            E.append(Event("v", f"o#{rng.integers(2)}", "rigid", ["V1", "V2"][rng.integers(2)], t,
                           t + float(rng.uniform(0.1, 0.8)), 0.1, Z, float(rng.uniform(0, 1)), "continuous"))
        M = merge(E, 0.25)
        for tau in (0.0, 0.2, 0.5, 0.8, 1.0):
            ok = [x for x in E if x.C >= tau and np.isfinite(x.Z)]
            assert key(trusted(M, tau)) == key(merge(ok, 0.25)), (trial, tau)


def test_crossfit_folds_are_scene_disjoint_and_balanced():
    """Code review item 2: cross-fitted VideoMAE features. Every train video in exactly one fold, all videos of a
    scene in the same fold, positive scenes spread evenly, same folds on every call (09 and 09b must agree)."""
    import pandas as pd
    from matter.data.splits import crossfit_folds
    rng = np.random.default_rng(1)
    rows = []
    for s in range(120):
        pos = s < 30
        for j in range(int(rng.integers(1, 6))):
            rows.append(dict(video_id=f"s{s}_{j}", scene=f"s{s}", y=int(pos and j == 0)))
    df = pd.DataFrame(rows)
    f = crossfit_folds(df, 5, seed=0)
    assert set(f) == set(range(5)) and len(f) == len(df)
    assert (df.assign(f=f).groupby("scene").f.nunique() == 1).all()
    pos_scenes = df.assign(f=f)[df.y == 1].groupby("f").scene.nunique()
    assert pos_scenes.min() == pos_scenes.max() == 6
    assert (crossfit_folds(df, 5, seed=0) == f).all()


def test_caption_context_words_match_whole_words_only():
    """Calibration review (12/06): substring matching caught 'filled' (static liquid) as pouring and
    'creating / features / beneath / meat' as eating, which made most train liquids pour_ctx or Unknown."""
    from matter.pipeline import POUR_RE, HEAT_RE, EAT_RE, MIX_RE
    pos = {POUR_RE: ["a man pours water", "water pouring into a cup", "the glass is being filled", "she fills the jug",
                     "a man pours a drink",
                     "coffee drips into a jar", "juice trickling down", "milk spilled on the table", "water flowing",
                     "she tops up the glass", "the sink drains", "a stream of water", "honey drizzled on toast",
                     "liquid splash around the container", "ladling soup into a bowl"],
           EAT_RE: ["a boy eats an apple", "drinking coffee", "she takes a bite", "he drank the milk"],
           HEAT_RE: ["butter melting in a pan", "boiling water", "a heated pan"],
           MIX_RE: ["stirring soup", "a blender on the counter", "paint being mixed", "stir and mix the rice"]}
    neg = {POUR_RE: ["a glass filled with water", "salmon fillets", "a downpour outside", "a dripless candle",
                     "an empty glass", "adding a splash of color", "a splash of colour", "scrub a black ladle"],
           EAT_RE: ["creating ripples", "featuring a cup", "beneath the table", "meat on a plate", "repeatedly",
                    "breathtaking", "neatly stacked", "rainy weather", "a bit of water", "a bird feeder",
                    "a man pours a drink", "soft drinks", "flames consuming the log"],
           HEAT_RE: ["a wheat field", "a freezer door", "steaming coffee", "french fries", "condensation on a glass"],
           MIX_RE: ["a mixture of colors", "a foam cup", "a milkshake", "a mix of green and red hues"]}
    for rx, caps in pos.items():
        assert all(rx.search(c) for c in caps)
    for rx, caps in neg.items():
        assert not any(rx.search(c) for c in caps)


def test_caption_context_words_match_every_verb_form():
    """All inflections are matched: -s / -es / -ies, -ed / -d / -ied, -ing (e-drop, consonant doubling) and the
    irregular forms, for every base of the four lists."""
    import re
    from matter.pipeline import POUR_RE, HEAT_RE, EAT_RE, MIX_RE, POUR_FORMS, HEAT_FORMS, EAT_FORMS, MIX_FORMS
    forms = {POUR_RE: ["pour", "pours", "poured", "pouring", "drip", "drips", "dripped", "dripping", "spill", "spilled",
                       "spilt", "spilling", "empties", "emptied", "emptying", "drizzles", "drizzled", "drizzling",
                       "squeezes", "trickled", "splashes", "fills", "filling", "topped up", "gets filled"],
             HEAT_RE: ["melts", "melted", "melting", "dissolves", "dissolving", "boils", "boiled", "froze", "freezing",
                       "simmering", "evaporates", "evaporated", "sizzled", "fried", "frying", "thawed"],
             EAT_RE: ["eats", "ate", "eaten", "eating", "bites", "bitten", "biting", "drank", "drinking",
                      "sips", "sipped", "sipping", "swallowed", "tasting", "fed", "feeding", "nibbles"],
             MIX_RE: ["mixes", "mixed", "mixing", "stirs", "stirred", "stirring", "whisks", "blended", "shakes",
                      "shook", "shaken", "shaking", "swirling", "foaming", "sloshes", "emulsifies", "agitating"]}
    for rx, fs in forms.items():
        for f in fs:
            assert rx.search(f"someone {f} it"), f
    for F in (POUR_FORMS, HEAT_FORMS, EAT_FORMS, MIX_FORMS):            # every generated form is matched as a word
        rx = re.compile(r"\b(?:" + "|".join(F) + r")\b")
        assert all(rx.search(f"x {f} y") for f in F if "\\" not in f and "(" not in f)


def test_context_block_ignores_new_relation_kinds():
    """08 crashed with KeyError 'insert': context features count pour / wipe / cut only (41-feature layout)."""
    import numpy as np
    from matter.engine.series import ObjSeries, Rel
    from matter.features import context_block
    t = np.arange(0, 5, 0.25)
    o = ObjSeries("v", "water", "liquid", t, np.ones_like(t), np.ones_like(t), np.ones_like(t, bool),
                  np.ones_like(t), np.ones_like(t))
    o.rels = [Rel("insert", +1, 1.0, 2.0, 0.8), Rel("melt", -1, 0.0, 5.0, 0.5), Rel("pour_ctx", 0, 0.0, 5.0, 0.3),
              Rel("pour", +1, 0.0, 1.0, 0.9)]
    f = context_block([o], 5.0)
    assert f.shape == (4,) and abs(f[1] - 0.2) < 1e-6 and abs(f[0] - 0.8) < 1e-6
