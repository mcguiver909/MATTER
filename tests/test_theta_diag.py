import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
spec = importlib.util.spec_from_file_location("td", ROOT / "scripts" / "25_theta_diag.py")
td = importlib.util.module_from_spec(spec)
spec.loader.exec_module(td)


def test_theta_matches_calibrate_and_endpoint_median_removes_single_sample_spikes():
    from matter.config import load_config
    from matter.engine.calibrate import calibrate
    from test_engine import make
    rng = np.random.default_rng(1)
    S = []
    for i in range(60):
        q = np.ones(24) + rng.normal(0, 0.01, 24)
        q[rng.integers(2, 22, 1)] *= 1.6                              # one isolated spike per series
        S.append(make(f"cn{i}", "rigid", q, seed=i))
    scene = {s.video_id: s.video_id for s in S}
    cfg = load_config(overrides=["engine.min_scenes_theta=20", "engine.min_scenes_other=10",
                                 "engine.min_windows_theta=50"])
    th = calibrate(S, scene, cfg)
    df = td.collect(S, scene, th, cfg, 0.25)
    T = td.theta_table(df, cfg["engine"]["alpha"], 20, 50, th).set_index(["mat", "proxy", "W"])
    k = ("rigid", "size", 0.5)
    assert abs(T.loc[k, "theta"] - th.theta[k]) < 1e-9               # same windows as calibrate()
    assert T.loc[k, "theta_endmed"] < T.loc[k, "theta"]               # spikes no longer set θ
    assert T.loc[k, "top_share_spike"] > 0.5
    assert T.loc[k, "theta_loso_min"] <= T.loc[k, "theta"] <= T.loc[k, "theta_loso_max"]


def test_funnel_counts_scenes_and_windows_monotone():
    from matter.config import load_config
    from matter.engine.calibrate import calibrate
    from test_engine import make
    S = [make(f"cn{i}", "rigid", np.ones(24), seed=i) for i in range(30)]
    S[0].q[:] = np.nan                                     # never measured
    scene = {s.video_id: f"sc{i // 2}" for i, s in enumerate(S)}
    cfg = load_config(overrides=["engine.min_scenes_theta=5", "engine.min_windows_theta=10"])
    th = calibrate(S, scene, cfg, n_boot=0)
    F = td.funnel(S, scene, th, cfg)
    g = F[(F.mat == "rigid") & (F.W == 0.5)].sort_values("stage_order")
    assert list(g.stage) == list(td.STAGES)
    assert (g.windows.diff().dropna() <= 0).all() and (g.scenes.diff().dropna() <= 0).all()
    assert g.scenes.iloc[0] == 15 and g.windows.iloc[1] < g.windows.iloc[0]


def test_funnel_uses_the_level_end_rule_of_norm_delta():
    """§2.3: a missing level value at a 1.5 s window end is replaced by a value within ±0.25 s; 0.5 s stays strict."""
    from matter.config import load_config
    from matter.engine.calibrate import calibrate
    from matter.engine.core import norm_delta
    from test_engine import make
    q = np.full(24, 0.5)
    q[6] = np.nan                                           # t = 1.5 s: end of the first 1.5 s window
    s = make("cn0", "liquid", q, seed=0)
    assert s.proxy == "level"
    cfg = load_config()
    th = calibrate([s], {"cn0": "sc0"}, cfg, n_boot=0)
    F = td.funnel([s], {"cn0": "sc0"}, th, cfg).set_index(["W", "stage"])
    meas = "measured_both_ends" if "measured_both_ends" in td.STAGES else td.STAGES[1]
    n_long = F.loc[(1.5, meas), "windows"]
    n_short = F.loc[(0.5, meas), "windows"]
    long_total = F.loc[(1.5, td.STAGES[0]), "windows"]
    short_total = F.loc[(0.5, td.STAGES[0]), "windows"]
    assert n_long == long_total                             # recovered by the ±0.25 s rule
    assert n_short == short_total - 2                       # windows ending at / starting at 1.5 s are lost
    assert np.isfinite(norm_delta(s, 0.0, 1.5, 1.5, None, "level"))
    assert not np.isfinite(norm_delta(s, 1.0, 1.5, 0.5, None, "level"))
