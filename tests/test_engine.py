import numpy as np
from matter.config import load_config
from matter.engine.series import ObjSeries, Rel, Disc
from matter.engine.calibrate import calibrate
from matter.engine.core import detect, video_score
from matter.engine.rules import run_variant, pvb_r09, pvb_r21
from matter.features import matter_features, raw_q_plus_features, raw_q_features

# small synthetic pool (60 scenes, ~180 long windows): the window minimum of the real data (300) is lowered here
CFG = load_config(overrides=["engine.min_scenes_theta=20", "engine.min_scenes_other=10", "engine.min_windows_theta=50"])


def make(vid, mat, q, fps=4.0, rels=(), disc=(), noise=0.005, seed=0):
    rng = np.random.default_rng(seed)
    q = np.asarray(q, float) + rng.normal(scale=noise, size=len(q))
    t = np.arange(len(q)) / fps
    return ObjSeries(vid, "obj#1", mat, t, q.astype(np.float32), np.full(len(q), 0.1, np.float32),
                     np.ones(len(q), bool), np.full(len(q), 0.9, np.float32), np.full(len(q), 0.9, np.float32),
                     list(disc), list(rels))


def normal_pool(n=60):
    S, scene = [], {}
    for i in range(n):
        S.append(make(f"cn_r{i}", "rigid", np.ones(24), seed=i))
        S.append(make(f"cn_l{i}", "liquid", np.full(24, 0.4), seed=100 + i, noise=0.004))
        # normal pour: level rises 0.05/s during 3 s
        q = np.full(32, 0.2)
        q[8:20] = 0.2 + 0.05 * (np.arange(12) / 4)
        q[20:] = q[19]
        S.append(make(f"cn_p{i}", "liquid", q, rels=[Rel("pour", +1, 2.0, 5.0, 0.9)], seed=200 + i, noise=0.003))
    for s in S:
        scene[s.video_id] = s.video_id
    return S, scene


def test_calibration_and_normal_videos_have_no_events():
    S, scene = normal_pool()
    th = calibrate(S, scene, CFG)
    assert ("rigid", "size", 0.5) in th.theta and ("liquid", "level", 1.5) in th.theta
    assert ("liquid", "level", "pour") in th.kappa and ("liquid", "level", "3-5s", "sink") in th.delta_min
    ev = [e for s in S for e in detect(s, th, CFG)[0]]
    # α = 1% per window with sliding windows -> sparse, weak false alarms; never V6 on normal pours
    assert len(ev) / len(S) < 0.5
    assert max(e.Z for e in ev) < 3.5
    # δ_min is the 5th percentile of normal pours -> about 5% of normal pour relations fall below it
    n_pour = sum(1 for s in S for r in s.rels if r.kind == "pour")
    assert sum(e.pattern == "V6" for e in ev) / n_pour <= 0.10


def test_planted_violations_are_detected_with_correct_pattern():
    S, scene = normal_pool()
    th = calibrate(S, scene, CFG)
    q = np.ones(24); q[12:] = 0.5                                   # sudden size drop -> V1
    ev, conf = detect(make("v1", "rigid", q, seed=7), th, CFG)
    assert any(e.pattern == "V1" and 2.5 <= e.t <= 3.2 for e in ev)
    q = np.full(32, 0.2)                                            # poured 3 s, level flat -> V6
    ev, _ = detect(make("v6", "liquid", q, rels=[Rel("pour", +1, 2.0, 5.0, 0.9)], seed=8), th, CFG)
    assert any(e.pattern == "V6" and abs(e.t - 2.0) < 1e-6 for e in ev)
    q = np.full(24, 0.4); q[8:14] = 0.15                            # vanish then recover -> V5
    ev, _ = detect(make("v5", "liquid", q, seed=9), th, CFG)
    assert {"V1", "V5"} <= {e.pattern for e in ev}


def test_relations_make_expected_rise_admissible():
    S, scene = normal_pool()
    th = calibrate(S, scene, CFG)
    q = np.full(32, 0.2); q[8:20] = 0.2 + 0.05 * (np.arange(12) / 4); q[20:] = q[19]
    s = make("pour_ok", "liquid", q, rels=[Rel("pour", +1, 2.0, 5.0, 0.9)], seed=11, noise=0.003)
    with_rel = [e for e in detect(s, th, CFG, use_relations=True)[0] if e.pattern in ("V2", "V4")]
    without = [e for e in detect(s, th, CFG, use_relations=False)[0] if e.pattern in ("V2", "V4")]
    assert len(with_rel) <= len(without)


def test_video_score_unknown_vs_zero():
    S, scene = normal_pool()
    th = calibrate(S, scene, CFG)
    ev, conf = detect(make("ok", "rigid", np.ones(24), seed=3, noise=0.002), th, CFG)
    sc, cov = video_score(ev, conf, 0.5)
    assert sc == 0.0 and cov["n_trusted"] > 0
    sc, cov = video_score([], [0.1, 0.2], 0.5)
    assert np.isnan(sc)


def test_discrete_vanish_and_ladder_runs():
    S, scene = normal_pool()
    th = calibrate(S, scene, CFG)
    s = make("disc", "rigid", np.ones(24), disc=[Disc("vanish", 3.0, 4.0, True, False, 0.95)], seed=4)
    s.q[12:] = np.nan
    ev, _ = detect(s, th, CFG)
    assert any(e.pattern == "V1" and e.source == "discrete" for e in ev)
    out = run_variant("R-full", {"disc": [s]}, th, CFG, 0.5)
    assert np.isfinite(out["disc"]["score"]) and out["disc"]["score"] > 0


def test_feature_shapes_and_fill_values():
    S, scene = normal_pool(30)
    th = calibrate(S, scene, CFG)
    s = make("f", "rigid", np.ones(24), seed=5)
    ev, conf = detect(s, th, CFG)
    f = matter_features([s], ev, conf, {"V1", "V2", "V3", "V4", "V5"}, 6.0, {}, 0.5)
    assert f.shape == (41,) and f[18 + 5] == -1.0 and f[18 + 6 + 1] == -1.0   # V6 not checkable, no event
    assert raw_q_features([s], CFG).shape == (21,)
    assert raw_q_plus_features([s], conf, 6.0, {}, CFG, 0.5).shape == (48,)
    # nothing evaluable -> coverage zeros
    f0 = matter_features([], [], [], set(), 6.0, {}, 0.5)
    assert f0[-2:].tolist() == [0.0, 0.0]


def test_pvbench_baseline_logic():
    b = np.tile([10, 10, 110, 110], (30, 1)).astype(float)
    assert pvb_r09([b], 200 * 200)["score"] == 5
    b2 = b.copy(); b2[15:, 2:] = [60, 60]
    assert pvb_r09([b2], 200 * 200)["score"] < 5
    areas = np.full((2, 30), 500.0)
    assert pvb_r21(areas)["score"] == 5
    areas[1, 15:] = 0
    assert pvb_r21(areas)["score"] < 5


def test_v6_unknown_when_lower_bound_inside_noise_and_source_role():
    from matter.engine.core import v6_spec, checkable
    S, scene = normal_pool()
    th = calibrate(S, scene, CFG)
    rel = Rel("pour", +1, 2.0, 5.0, 0.9)
    s = make("x", "liquid", np.full(32, 0.2), rels=[rel], seed=12)
    assert v6_spec(s, rel, th, CFG, "level") is not None and "V6" in checkable(s, th, CFG)
    eps = th.eps_m[("liquid", "level")]
    th.delta_min[("liquid", "level", "3-5s", "sink")] = eps * 0.9          # lower bound inside noise
    assert v6_spec(s, rel, th, CFG, "level") is None
    assert not any(e.pattern == "V6" for e in detect(s, th, CFG)[0]) and "V6" not in checkable(s, th, CFG)
    # source role has no calibrated δ_min in this pool -> Unknown, not a violation
    src = Rel("pour", -1, 2.0, 5.0, 0.9)
    assert v6_spec(make("y", "liquid", np.full(32, 0.6), rels=[src]), src, th, CFG, "level") is None


def test_reverse_change_is_tagged():
    S, scene = normal_pool()
    th = calibrate(S, scene, CFG)
    q = np.full(32, 0.5); q[8:20] = 0.5 - 0.04 * (np.arange(12) / 4); q[20:] = q[19]   # poured into, but drops
    ev, _ = detect(make("rev", "liquid", q, rels=[Rel("pour", +1, 2.0, 5.0, 0.9)], seed=13, noise=0.002), th, CFG)
    assert any(e.pattern == "V6" and "reverse" in e.tags for e in ev)
    assert any(e.pattern in ("V1", "V3") and "reverse" in e.tags for e in ev)


def test_calibration_uses_reference_stability_like_detection():
    """12/07 pre-registration §6.1: θ windows go through the same reference-stability check as detection.
    Isolated spikes in the reference window inflated θ above 1 (unreachable in detection)."""
    from matter.config import load_config
    rng = np.random.default_rng(0)
    S = []
    for i in range(60):
        q = np.ones(24) + rng.normal(0, 0.01, 24)
        q[rng.integers(0, 24, 2)] *= 3.0                              # isolated mask / depth spikes
        S.append(make(f"cn{i}", "rigid", q, seed=i))
    scene = {s.video_id: s.video_id for s in S}
    base = ["engine.min_scenes_theta=20", "engine.min_scenes_other=10", "engine.min_windows_theta=50"]
    on = calibrate(S, scene, load_config(overrides=base + ["engine.calib_ref_stability=true"]))
    off = calibrate(S, scene, load_config(overrides=base + ["engine.calib_ref_stability=false"]))
    assert on.slope == off.slope                                      # the slope pass itself is unchanged
    k = ("rigid", "size", 0.5)
    assert off.theta[k] > 1.0 and on.theta[k] < 1.0                   # reachable again in detection
    for kk in on.theta:                                               # the check only removes windows
        assert on.n_windows[("theta",) + kk] <= off.n_windows[("theta",) + kk]


def test_level_channel_split_makes_mixed_window_unknown():
    import numpy as np
    from matter.engine.series import ObjSeries
    from matter.engine.core import norm_delta, rel_delta
    from matter.engine.series import Rel
    t = np.arange(0, 2.0, 0.1)
    q = np.where(t < 1.0, 0.6, 0.3).astype(np.float32)
    ch = np.array(["abs" if x < 1.0 else "rel" for x in t], dtype=object)
    z = np.ones_like(t, dtype=np.float32)
    mk = lambda c: ObjSeries("v", "cup#1", "liquid", t, q, z, z > 0, z, z, chan=c)
    assert np.isnan(norm_delta(mk(ch), 0.5, 1.5, 1.0, None, "level"))           # abs -> rel: Unknown
    assert abs(norm_delta(mk(None), 0.5, 1.5, 1.0, None, "level") + 0.3) < 1e-6  # switch off: old behaviour
    assert abs(norm_delta(mk(ch), 1.1, 1.5, 0.4, None, "level")) < 1e-6         # same channel: measured
    cfg = {"interaction": {"v6_window_s": 0.3, "v6_search_s": 0.6}}
    r = Rel("pour", 0, 0.9, 1.1, 1.0)
    assert np.isnan(rel_delta(mk(ch), r, cfg, "level"))
    assert abs(rel_delta(mk(None), r, cfg, "level") + 0.3) < 1e-6


def test_level_end_nearest_only_for_long_windows_and_level():
    import numpy as np
    from matter.engine.series import ObjSeries
    from matter.engine.core import norm_delta, configure
    configure({"engine": {"windows": {"long": 1.5}, "level_end_nearest_s": 0.25}})
    t = np.round(np.arange(0, 3.0, 0.25), 2)
    q = np.where(t < 1.5, 0.6, 0.4).astype(np.float32)
    q[t == 1.75] = np.nan                       # window [0.25, 1.75] has no value at its end
    z = np.ones_like(t, dtype=np.float32)
    o = ObjSeries("v", "water#1", "liquid", t, q, z, z > 0, z, z)
    assert abs(norm_delta(o, 0.25, 1.75, 1.5, None, "level") + 0.2) < 1e-6      # nearest within 0.25 s used
    q2 = q.copy(); q2[(t >= 1.5) & (t <= 2.0)] = np.nan                         # nothing within 0.25 s
    o2 = ObjSeries("v", "water#1", "liquid", t, q2, z, z > 0, z, z)
    assert np.isnan(norm_delta(o2, 0.25, 1.75, 1.5, None, "level"))
    q3 = q.copy(); q3[t == 0.75] = np.nan                                      # 0.5 s window stays strict
    o3 = ObjSeries("v", "water#1", "liquid", t, q3, z, z > 0, z, z)
    assert np.isnan(norm_delta(o3, 0.25, 0.75, 0.5, None, "level"))
    configure({"engine": {"windows": {"long": 1.5}, "level_end_nearest_s": 0.0}})
    assert np.isnan(norm_delta(o, 0.25, 1.75, 1.5, None, "level"))             # switch off
    configure({"engine": {"windows": {"long": 1.5}, "level_end_nearest_s": 0.25}})
