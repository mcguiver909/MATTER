import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))


def test_scale_stats_counts_units(tmp_path):
    from test_engine import make
    from matter.engine.series import Rel
    from matter.pipeline import save
    V = pd.DataFrame(dict(video_id=["a", "b", "c"], filename=["a.mp4", "b.mp4", "c.mp4"], scene=["s1", "s1", "s2"],
                          model=["sora", "wan", "sora"], subset=["P", "CN", "HN"], split=["train", "val", "test"]))
    V.to_pickle(tmp_path / "videos.pkl")
    q = np.r_[np.ones(12), np.full(4, np.nan)]
    for v in ("a", "b"):
        o = make(v, "liquid", q, rels=[Rel("pour", 1, 0.5, 2.0, 0.9)])
        save(dict(objs=[o], stats={}, duration=4.0), tmp_path / "series" / f"{v}.pkl")
    import pickle
    from matter.engine.core import Event
    (tmp_path / "results").mkdir(exist_ok=True)
    ev = {"R-full": {"a": [Event("a", "obj#1", "liquid", "V1", 1.0, 1.5, .2, 3.0, .9, "continuous"),
                           Event("a", "obj#1", "liquid", "V2", 3.0, 3.5, .2, 3.0, .1, "continuous")],
                     "c": [Event("c", "obj#1", "rigid", "V1", 1.0, 1.5, .2, 3.0, .9, "continuous")]}}
    pickle.dump(dict(events=ev, chosen={"R-full": dict(tau_c=0.5)}), open(tmp_path / "results" / "rule_events.pkl", "wb"))
    r = subprocess.run([sys.executable, str(ROOT / "scripts/31_scale_stats.py"), "--set", f"paths.work={tmp_path}",
                        "--level-marks", str(tmp_path / "none.csv")], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    S = pd.read_csv(tmp_path / "results" / "scale_stats.csv").set_index("unit")["count"]
    assert S["generated videos"] == 3 and S["source scenes"] == 2
    assert S["videos with measurement output (tracked)"] == 2
    assert S["frames tracked (duration x SAM fps)"] == 64
    assert S["object tracks: liquid"] == 2 and S["detected interaction spans: pour"] == 2
    assert S["windows with both ends measured: liquid, W = 0.5 s"] > 0
    assert S["R-full trusted events at tau_C=0.5 (train+val)"] == 1        # untrusted and test events left out
