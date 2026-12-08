"""prereg §15 evaluation on the human-checked statements: join, per-statement grading and the summary."""
import importlib.util
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("hs", ROOT / "scripts" / "33_human_subset.py")
hs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hs)


def _ev(vid, pat, t):
    from matter.engine.core import Event
    return Event(vid, "obj#1", "rigid", pat, t, t + 0.5, 0.1, 3.0, 0.9, "discrete")


def test_join_by_number_and_text_fallback():
    H = pd.DataFrame({"no": [1, 2, 3], "사람_보존위반": ["Y", "N", "U"], "사람_패턴": ["V1", None, None],
                      "statement": [" a at 1.9s ", "b", "c"]})
    K = pd.DataFrame({"id": [1, 2, 3], "statement": ["a at 1.9s", "c", "b"], "video_id": ["va", "vc", "vb"]})
    J = hs.join(H, K)
    assert list(J.video_id) == ["va", "vb", "vc"] and list(J.human) == ["Y", "N", "U"]
    with pytest.raises(SystemExit):
        hs.join(H, K.assign(statement=["x", "y", "z"], id=[7, 8, 9]))


def test_first_time_matches_gt_rule():
    assert hs.first_time("at 2.2s, the cup") == 2.2
    assert hs.first_time("from 1.2 seconds to 4.5s") == 1.2
    assert np.isnan(hs.first_time("no time here"))


def test_rows_and_summary():
    J = pd.DataFrame(dict(no=[1, 2, 3, 4], human=["Y", "Y", "N", "N"], human_pattern=["V1", "V2", None, None],
                          statement=["at 2.0s it vanishes", "appears at 5s", "x", "y"],
                          video_id=["v1", "v2", "v3", "v4"]))
    verdict = {"v1": "violation", "v2": "consistent", "v3": "violation", "v4": "no_theta"}
    events = {"v1": [_ev("v1", "V1", 2.3)], "v3": [_ev("v3", "V2", 1.0)]}
    mat = {v: "rigid" for v in verdict}
    R = hs.statement_rows(J, verdict, events, mat)
    r1 = R.set_index("no").loc[1]
    assert r1.pattern_hit and r1["time_any_0.5"] and r1["time_pat_0.5"] and r1.t_statement == 2.0
    r2 = R.set_index("no").loc[2]
    assert not r2.pattern_hit and not r2["time_any_1.0"]
    T = hs.summary(R, n_boot=50).set_index(["material", "metric"])
    assert T.loc[("all", "1 violation rate Y-N (videos)"), "value"] == pytest.approx(0.0)   # 1/2 - 1/2
    assert T.loc[("all", "1 verdict share N: no_theta"), "value"] == pytest.approx(0.5)
    assert T.loc[("all", "2 pattern hit V1"), "value"] == 1.0
    assert T.loc[("all", "3 time match ±0.5s (any pattern)"), "of"] == 2


def test_unprocessed_videos_are_counted_not_graded():
    J = pd.DataFrame(dict(no=[1, 2, 3], human=["Y", "N", "N"], human_pattern=["V1", None, None],
                          statement=["at 2.0s", "x", "y"], video_id=["v1", "v2", "v3"],
                          subset=["P", "HN", "HN_rest"], processed=[True, True, False]))
    verdict = {"v1": "violation", "v2": "consistent", "v3": "untracked"}
    R = hs.statement_rows(J, verdict, {"v1": [_ev("v1", "V1", 2.0)]}, {v: "rigid" for v in verdict})
    T = hs.summary(R, n_boot=20)
    base = T[(T.material == "all") & (T.metric == "1 violation rate Y-N (videos)")].iloc[0]
    assert base.n_videos == 2 and base.value == pytest.approx(1.0)       # v3 is not in the denominator
    np_ = T[T.material == "not processed"].iloc[0]
    assert np_.metric == "0 not processed: HN_rest" and np_.n == 1
