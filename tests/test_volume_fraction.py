"""12/08 exploratory: liquid fill fraction by slice integration (구분구적법) vs the row-based h/H."""
import numpy as np
from matter.measure.liquid import volume_fraction, fill_level, row_hull

H = W = 220
YY, XX = np.mgrid[:H, :W]


def _scene(tilt_deg, row, R=30, half=60, cone=0.0, seed=0):
    th = np.radians(tilt_deg)
    u = (XX - 110) * np.cos(th) + (YY - 110) * np.sin(th)
    s = -(XX - 110) * np.sin(th) + (YY - 110) * np.cos(th)
    ct = (abs(u) < R * (1 + cone * s / half)) & (abs(s) < half)
    lt = ct & (YY >= row)
    rng = np.random.default_rng(seed)
    N = 300000
    S = rng.uniform(-half, half, N)
    rr = R * (1 + cone * S / half)
    U = rr * np.sqrt(rng.uniform(0, 1, N)) * np.cos(rng.uniform(0, 2 * np.pi, N))
    Y = 110 + U * np.sin(th) + S * np.cos(th)
    truth = float(np.sum(rr ** 2 * (Y >= row)) / np.sum(rr ** 2))     # 3D volume share below the surface
    return ct, lt, truth


def test_upright_cylinder_equals_height_ratio():
    c = np.zeros((H, W), bool)
    c[40:160, 70:130] = True
    lq = c.copy()
    lq[:100] = False
    assert abs(volume_fraction(c, lq)["q"] - 0.5) < 1e-6


def test_tilted_and_tapered_containers_match_3d_volume():
    errs_vol, errs_hh = [], []
    for tilt in (0, 20, 35):
        for cone in (0.0, 0.4):
            for row in (95, 115, 135):
                ct, lt, truth = _scene(tilt, row, cone=cone)
                errs_vol.append(abs(volume_fraction(ct, lt)["q"] - truth))
                errs_hh.append(abs(fill_level(ct, lt, tilt_max=90)["q"] - truth))
    assert max(errs_vol) < 0.02
    assert np.mean(errs_vol) < np.mean(errs_hh) / 5


def test_volume_is_unchanged_when_the_same_amount_is_tilted():
    # same 3D volume share at 0 and 30 deg: the slice estimate agrees, the height ratio does not
    ct0, lt0, v0 = _scene(0, 120)
    rows = np.arange(60, 170)
    best = min(rows, key=lambda r: abs(_scene(30, r)[2] - v0))
    ct1, lt1, v1 = _scene(30, best)
    assert abs(v1 - v0) < 0.02
    assert abs(volume_fraction(ct1, lt1)["q"] - volume_fraction(ct0, lt0)["q"]) < 0.03


def test_invalid_and_hull():
    assert not volume_fraction(np.zeros((H, W), bool), np.zeros((H, W), bool))["valid"]
    m = np.zeros((5, 7), bool)
    m[2, [1, 5]] = True
    assert row_hull(m)[2, 1:6].all() and row_hull(m).sum() == 5


def test_pipeline_runs_with_volume_proxy():
    """The switch through the whole measurement (12/08: a missing reason code made every video fail)."""
    import copy
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    import test_pipeline_smoke as S
    from matter.pipeline import measure
    row = dict(video_id="v", caption="Water is poured from the kettle into the cup on the table.")
    out = {}
    for proxy in ("height", "volume"):
        cfg = copy.deepcopy(S.CFG)
        cfg["measure"]["level_proxy"] = proxy
        o = measure(row, S.fake_P(True), cfg)
        lv = [x for x in o["objs"] if x.proxy == "level"]
        assert lv and np.isfinite(lv[0].q).mean() > 0.8
        out[proxy] = (lv[0].q, o["stats"]["level_reasons"])
    assert out["volume"][1]["vol"] > 0 and out["height"][1]["vol"] == 0
    qv = out["volume"][0][np.isfinite(out["volume"][0])]
    assert qv[-1] > qv[0] + 0.15                               # the pour still shows as a rise
