import numpy as np
from matter.measure.interaction import detect_pour, detect_wipe, detect_cut, runs

H, W, FPS, T = 60, 80, 10, 40


def box(y0, y1, x0, x1):
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = True
    return m


def tilted(y0, x0, h=14, w=8, slope=0.8):
    m = np.zeros((H, W), bool)
    for i in range(h):
        x = int(x0 + i * slope)
        m[y0 + i, x:x + w] = True
    return m


def test_runs_bridge_short_gaps():
    f = np.array([1, 1, 0, 1, 1, 0, 0, 0, 1], bool)
    assert runs(f, 1) == [(0, 5), (8, 9)]


def test_pour_identifies_source_sink_and_interval():
    src = {t: tilted(5, 10) for t in range(T)}            # upper, tilted kettle
    sink = {t: box(40, 58, 20, 50) for t in range(T)}     # lower cup
    stream = {t: box(18, 41, 22, 25) for t in range(10, 35) if t != 20}   # one-frame dropout
    rels = detect_pour(stream, {0: src, 1: sink}, T, FPS)
    assert len(rels) == 1
    r = rels[0]
    assert (r.src, r.dst, r.evidence) == (0, 1, "mask") and abs(r.t_s - 1.0) < 1e-9 and abs(r.t_e - 3.5) < 1e-9
    assert 0.5 < r.c <= 1
    upright = {t: box(5, 19, 10, 18) for t in range(T)}
    assert detect_pour(stream, {0: upright, 1: sink}, T, FPS) == []      # no tilt, no tap -> no pour


def test_pour_from_tap_and_flow_only_evidence_is_weak():
    sink = {t: box(40, 58, 20, 50) for t in range(T)}
    tap = {t: box(5, 12, 20, 30) for t in range(T)}
    stream = {t: box(11, 41, 22, 25) for t in range(5, 30)}
    r = detect_pour(stream, {1: sink}, T, FPS, taps={7: tap})
    assert len(r) == 1 and r[0].src is None and r[0].dst == 1
    src = {t: tilted(5, 10) for t in range(T)}
    flows = {}
    for t in range(0, T, 2):
        f = np.zeros((H, W, 2), np.float32)
        f[..., 1] = 3.0                                 # downward motion everywhere
        flows[t] = f
    r = detect_pour(None, {0: src, 1: sink}, T, FPS, flows=flows, flow_scale=1.0, gap_s=0.2)
    assert r and all(x.evidence == "flow" and x.c <= 0.4 for x in r)


def test_wipe_requires_motion_and_depth_agreement():
    liquid = {t: box(30, 40, 10, 70) for t in range(T)}
    tool = {t: box(25, 32, 10 + t, 20 + t) for t in range(T)}
    r = detect_wipe(tool, liquid, T, FPS, diag=np.hypot(H, W))
    assert len(r) == 1 and r[0].kind == "wipe"
    still = {t: box(25, 32, 10, 20) for t in range(T)}
    assert detect_wipe(still, liquid, T, FPS, diag=np.hypot(H, W)) == []
    depth = {t: np.where(box(25, 32, 0, W), 0.5, 1.0) for t in range(T)}   # tool floats 50% nearer
    assert detect_wipe(tool, liquid, T, FPS, depth=depth, diag=np.hypot(H, W)) == []


def test_cut_needs_motion_into_object():
    obj = {t: box(30, 50, 30, 50) for t in range(T)}
    knife_down = {t: box(10 + t // 2, 31 + t // 2, 38, 41) for t in range(T)}
    assert len(detect_cut(knife_down, obj, T, FPS)) == 1
    flows = {t: np.dstack([np.zeros((H, W)), -np.ones((H, W)) * 2]).astype(np.float32) for t in range(T)}
    knife_still = {t: box(20, 31, 38, 41) for t in range(T)}
    assert detect_cut(knife_still, obj, T, FPS, flows=flows, flow_scale=1.0) == []   # moving away
