import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
spec = importlib.util.spec_from_file_location("tz", ROOT / "scripts" / "30_teaser_candidates.py")
tz = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tz)


def test_plot_case_draws_frames_and_curve(tmp_path):
    import cv2
    from test_engine import make
    vid = tmp_path / "v.mp4"
    w = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for i in range(40):
        w.write(np.full((48, 64, 3), i * 5, np.uint8))
    w.release()
    o = make("v", "rigid", np.r_[np.ones(10), np.full(6, np.nan)])
    tz.plot_case(tmp_path / "c.png", vid, o, {"MATTER": 2.0, "expert": 2.2}, "test")
    assert (tmp_path / "c.png").stat().st_size > 1000
    assert tz.POUR.search("Coffee is poured into a mug") and not tz.POUR.search("a pourable sauce")
