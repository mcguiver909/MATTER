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
