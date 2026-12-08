"""v2 (12/08, prereg §14): within-video tolerance for liquids and caption-gated V6."""
import copy
import numpy as np
from matter.config import load_config
from matter.engine.calibrate import calibrate
from matter.engine.core import detect, checkable, self_sigma, theta_of
from matter.engine.series import Rel
from test_engine import make


def _cfg(mode):
    cfg = copy.deepcopy(load_config())
    cfg["engine"]["liquid_tolerance"] = mode
    cfg["engine"]["min_scenes_theta"] = 5
    cfg["engine"]["min_windows_theta"] = 20
    return cfg


def _liquid(vid, q, seed, rels=(), pour_caption=False):
    s = make(vid, "liquid", np.asarray(q, float), seed=seed)
    s.rels += list(rels)
    s.ctx = {"caption_pour": pour_caption}
    return s


def _normal(n=12):
    rng = np.random.default_rng(0)
    return [_liquid(f"cn{i}", 0.5 + rng.normal(0, 0.01, 32), i) for i in range(n)]


def test_dataset_mode_has_no_liquid_theta_but_self_mode_calibrates_k():
    S = _normal()
    scene = {s.video_id: f"sc{i}" for i, s in enumerate(S)}
    th0 = calibrate(S, scene, _cfg("dataset"))
    th1 = calibrate(S, scene, _cfg("self"))
    assert not th0.self_k
    assert set(th1.self_k) == {0.5, 1.5} and all(np.isfinite(v) and v > 0 for v in th1.self_k.values())
    assert len(th1.self_null[0.5]) >= 20


def test_jump_is_detected_only_with_self_tolerance():
    S = _normal()
    scene = {s.video_id: f"sc{i}" for i, s in enumerate(S)}
    cfg0, cfg1 = _cfg("dataset"), _cfg("self")
    th0, th1 = calibrate(S, scene, cfg0), calibrate(S, scene, cfg1)
    cfg0["engine"]["min_scenes_theta"] = cfg1["engine"]["min_scenes_theta"] = 20   # no dataset θ for liquid here
    th0.theta, th1.theta = {}, {}
    q = 0.3 + np.random.default_rng(5).normal(0, 0.01, 32)
    q[16:] += 0.4                                         # the cup refills by itself at 4 s
    v = _liquid("p", q, 99)
    ev0, _ = detect(v, th0, cfg0)
    ev1, _ = detect(v, th1, cfg1)
    assert not [e for e in ev0 if e.source == "continuous"]
    e = [e for e in ev1 if e.pattern == "V2" and e.source == "continuous"]
    assert e and np.isfinite(e[0].Z) and abs(e[0].t - 4.0) <= 0.5
    calm = _liquid("cn_test", 0.5 + np.random.default_rng(7).normal(0, 0.01, 32), 7)
    calm_r = [e.r for e in detect(calm, th1, cfg1)[0] if e.source == "continuous"]
    assert all(r < e[0].r / 20 for r in calm_r)          # only 1%-level borderline windows, far below a real jump


def test_v6_needs_caption_and_a_pour_and_no_rise():
    S = _normal()
    scene = {s.video_id: f"sc{i}" for i, s in enumerate(S)}
    cfg = _cfg("self")
    th = calibrate(S, scene, cfg)
    th.theta = {}
    pour = Rel("pour", 1, 2.0, 5.0, 0.9)
    flat = 0.4 + np.random.default_rng(3).normal(0, 0.01, 32)
    rise = flat.copy()
    rise[(np.arange(32) / 4.0) >= 5.0] += 0.3
    v6 = lambda s: [e for e in detect(s, th, cfg)[0] if e.pattern == "V6"]
    assert v6(_liquid("a", flat, 1, [pour], pour_caption=True))               # poured, nothing rose
    assert not v6(_liquid("b", rise, 2, [pour], pour_caption=True))           # poured and it rose
    assert not v6(_liquid("c", flat, 3, [pour], pour_caption=False))          # caption does not ask for a pour
    assert not v6(_liquid("d", flat, 4, [], pour_caption=True))               # caption alone is not evidence
    assert "V6" in checkable(_liquid("e", flat, 5, [pour], pour_caption=True), th, cfg)


def test_self_sigma_needs_enough_quiet_windows():
    cfg = _cfg("self")
    th = calibrate(_normal(), {f"cn{i}": f"sc{i}" for i in range(12)}, cfg)
    th.theta = {}
    short = _liquid("s", [0.5, 0.5, 0.51, 0.5, 0.5, 0.49], 1)
    assert self_sigma(th, short, "level", 0.5) is None
    assert theta_of(th, short, "level", 0.5) is None


def test_old_pickled_series_without_ctx_still_work():
    """work/series files written before 12/08 have no ctx: unpickling fills the default, replace and detect run."""
    import pickle
    from dataclasses import replace
    s = make("old", "liquid", np.full(16, 0.5))
    del s.__dict__["ctx"]
    old = pickle.loads(pickle.dumps(s))
    assert old.ctx == {}
    replace(old, q=old.q)
    cfg = _cfg("dataset")
    th = calibrate(_normal(), {f"cn{i}": f"sc{i}" for i in range(12)}, cfg)
    detect(old, th, cfg)


def test_old_pickled_thresholds_get_v2_defaults():
    import pickle
    from matter.engine.core import Thresholds
    th = Thresholds()
    for k in ("self_k", "self_null", "self_floor", "self_min_windows"):
        del th.__dict__[k]
    old = pickle.loads(pickle.dumps(th))
    assert old.self_k == {} and old.self_floor == 0.02 and old.self_min_windows == 4
