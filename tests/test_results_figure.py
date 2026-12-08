import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
spec = importlib.util.spec_from_file_location("rf", ROOT / "scripts" / "29_results_figure.py")
rf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rf)


def synthetic():
    rng = np.random.default_rng(0)
    dh = rng.normal(0, 0.08, 29)
    W = pd.DataFrame(dict(variant="final", readable=["Y"] * 29 + ["N"] * 15,
                          d_human=list(dh) + [np.nan] * 15,
                          d_code=list(dh + rng.normal(0, 0.02, 29)) + [np.nan] * 12 + [0.1] * 3))
    W.loc[[3, 7], "d_code"] = np.nan
    pairs = pd.DataFrame(dict(t_gt=rng.uniform(0, 5, 20), t_pred=0))
    pairs["t_pred"] = pairs.t_gt + rng.uniform(-0.4, 0.4, 20)
    e5 = {"time": dict(matched="20/55", median_abs_dt=0.18, P=0.3, R=0.36)}
    F = []
    for (m, p, sc) in [("rigid", "size", 155), ("liquid", "level", 50), ("liquid_surface", "area3d", 60)]:
        for k, st in enumerate(rf.STAGE_LABEL):
            F.append(dict(mat=m, proxy=p, W=0.5, stage_order=k, stage=st, scenes=int(sc * (1 - 0.25 * k) if m != "liquid" else [50, 37, 27, 10][k]), windows=100 * (4 - k)))
    F.append(dict(mat="liquid", proxy="level", W="pour", stage_order=3, stage="pour_sink_measured", scenes=1, windows=np.nan))
    C = pd.DataFrame(dict(subset=["P", "HN", "CN"], evaluable_rate=[0.62, 0.55, 0.58]))
    return W, pairs, e5, pd.DataFrame(F), C


def test_panels_render_and_report_numbers(tmp_path):
    import matplotlib.pyplot as plt
    from matter.engine.core import Event, trusted
    W, pairs, e5, F, C = synthetic()
    V = pd.DataFrame(dict(video_id=[f"v{i}" for i in range(10)], subset="P", split="test",
                          model=["Sora 2", "Veo 3.1"] * 5))
    ev = {"v0": [Event("v0", "cup#1", "rigid", "V1", 1.0, 1.5, 1.0, 3.0, 0.9, "discrete")]}
    fig, axs = plt.subplots(1, 4, figsize=(7, 1.9))
    out = {}
    rf.panel_level(axs[0], W, "final", out)
    rf.panel_time(axs[1], pairs, e5, out)
    rf.panel_funnel(axs[2], F, C, 20, 0.5, out)
    rf.panel_generators(axs[3], V, ev, 0.5, trusted, out)
    fig.savefig(tmp_path / "r.png")
    assert out["a"]["readable"] == 29 and out["a"]["measured"] == 27 and out["a"]["unreadable_withheld"] == 12
    assert out["b"]["matched"] == "20/55" and out["c"]["pour_scenes"] == 1
    assert out["d"]["rate"][0][0] == 0.2                    # 1 of 5 Sora videos has a rigid V1
    fig2, ax = plt.subplots()
    rf.panel_level(ax, None, "final", {})                   # missing input -> placeholder, no crash
