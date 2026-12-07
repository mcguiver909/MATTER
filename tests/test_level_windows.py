import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("lw", ROOT / "scripts" / "22_level_windows.py")
lw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lw)


def test_windows_pair_frames_half_a_second_apart_and_label_kind():
    fps = 24.0
    frames = list(range(0, 24 * 4, 6))                 # 4 fps samples over 4 s
    reasons = {f: "ok:0.40" for f in frames}
    reasons[12] = "edge:T"                             # refused at one end
    reasons[30] = "rel:B"
    reasons[36] = "topdown"
    w = lw.windows_for(frames, reasons, fps, 0.5)
    assert all(fb - fa == 12 for fa, fb, _ in w)       # 0.5 s = 12 frames
    assert all(w[k][1] <= w[k + 1][0] for k in range(len(w) - 1))   # non-overlapping
    kinds = {(fa, fb): k for fa, fb, k in w}
    assert kinds[(0, 12)] == "refused" and kinds[(24, 36)] == "measured"
    assert lw.channel("ok:0.4") == "abs" and lw.channel("rel:B") == "rel" and lw.channel("topdown") == "area"
    assert lw.channel("occluded:hand") == "-"


def test_sample_balances_measured_and_refused():
    c = [("o", i, i + 1, "measured") for i in range(10)] + [("o", 100 + i, 101 + i, "refused") for i in range(2)]
    s = lw.sample(c, 6)
    assert len(s) == 6 and sum(x[-1] == "refused" for x in s) == 2
    assert len(lw.sample(c[:2], 6)) == 2
