import numpy as np
from matter.measure.rigid import umeyama, ransac_similarity, rigid_quantity
from matter.measure.liquid import fill_level, container_geometry
from matter.measure.existence import detect_transitions


def _rot(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def test_umeyama_recovers_similarity():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 3))
    s, R, t = 1.7, _rot(0.4), np.array([0.3, -1, 2])
    Y = (s * (R @ X.T)).T + t
    s2, R2, t2 = umeyama(X, Y)
    assert abs(s2 - s) < 1e-9 and np.allclose(R2, R) and np.allclose(t2, t)


def test_ransac_with_outliers():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 3))
    Y = (1.2 * (_rot(0.2) @ X.T)).T + 0.5
    Y[:40] += rng.normal(scale=3, size=(40, 3))
    r = ransac_similarity(X, Y, iters=300, thresh=0.02, rng=rng)
    assert r["ok"] and abs(r["s"] - 1.2) < 1e-3 and r["inlier_ratio"] > 0.75


def test_rigid_quantity_removes_depth_scale_drift():
    """Whole scene scaled by monocular depth drift 1.3: object unchanged -> q≈1; object shrunk -> q<1."""
    rng = np.random.default_rng(2)
    bg, ob = rng.normal(size=(300, 3)) * 3, rng.normal(size=(150, 3)) * 0.3
    drift = 1.3
    r = rigid_quantity(bg, bg * drift, ob, ob * drift, rng=rng)
    assert r["valid"] and abs(r["q"] - 1) < 1e-3
    r = rigid_quantity(bg, bg * drift, ob, ob * drift * 0.8, rng=rng)
    assert r["valid"] and abs(r["q"] - 0.8 ** 3) < 1e-3


def test_fill_level_median_ignores_stream():
    H, W = 100, 60
    cont = np.zeros((H, W), bool)
    cont[20:90, 10:50] = True
    liq = np.zeros_like(cont)
    liq[60:90, 10:50] = True              # level at 60 -> h = 89-60 = 29 of 70
    stream = np.zeros_like(cont)
    stream[0:60, 28:32] = True
    liq |= stream                         # stream mask would bias a max-based estimate
    r = fill_level(cont, liq, stream)
    assert r["valid"] and abs(r["q"] - 29 / 70) < 0.02
    tilted = np.zeros((H, W), bool)
    for y in range(20, 90):
        tilted[y, max(0, y // 2 - 5):y // 2 + 15] = True
    assert container_geometry(tilted)["tilt"] > 15
    wide = np.zeros((H, W), bool)
    wide[60:80, 5:55] = True                                  # upright wide bowl
    assert container_geometry(wide)["tilt"] < 1
    assert not fill_level(tilted, liq)["valid"]


def _present(T, gaps):
    p = np.ones(T, bool)
    for a, b in gaps:
        p[a:b] = False
    return p


def test_transient_vanish_is_checked_over_the_gap_and_reappearance_separately():
    fps, T = 30, 180
    p = _present(T, [(60, 66)])           # 0.2 s gap, then back
    box = np.tile([0.4, 0.4, 0.1, 0.1], (T, 1)).astype(float)
    tr = detect_transitions(p, fps, box, np.zeros(T, bool), np.zeros(T), min_gap_frames=3)
    v = [x for x in tr if x.kind == "vanish"][0]
    a = [x for x in tr if x.kind == "appear"][0]
    assert v.transient and v.verified and v.gap_end == 66
    assert a.verified and a.t_index == 66


def test_occlusion_and_edge_block_verification():
    fps, T = 30, 180
    p = _present(T, [(90, T)])            # persistent vanishing
    box = np.tile([0.4, 0.4, 0.1, 0.1], (T, 1)).astype(float)
    occ = np.zeros(T, bool)
    occ[95] = True
    tr = detect_transitions(p, fps, box, occ, np.zeros(T))
    assert not tr[0].verified and tr[0].reason == "occluded"
    box[:, 0] = np.linspace(0.80, 0.96, T)          # moving toward the right edge, then gone
    tr = detect_transitions(p, fps, box, np.zeros(T, bool), np.zeros(T))
    assert not tr[0].verified and tr[0].reason == "edge"


def test_flicker_shorter_than_min_gap_is_ignored():
    fps, T = 30, 120
    p = _present(T, [(50, 52)])
    tr = detect_transitions(p, fps, np.tile([0.4, 0.4, 0.1, 0.1], (T, 1)).astype(float), np.zeros(T, bool), np.zeros(T),
                            min_gap_frames=3)
    assert tr == []
