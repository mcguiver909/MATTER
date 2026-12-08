import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
spec = importlib.util.spec_from_file_location("ra", ROOT / "scripts" / "26_registered_analyses.py")
ra = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ra)


def test_material_presence_ignores_tools():
    from matter.features import material_presence
    from test_engine import make
    a = make("v", "rigid", np.ones(8))
    b = make("v", "liquid", np.ones(8))
    hand = make("v", "deformable", np.ones(8))
    hand.obj = "hand#1"
    l1, m4 = material_presence([a, hand])
    assert l1[0] == 0 and list(m4) == [1, 0, 0, 0]
    l1, m4 = material_presence([a, b])
    assert l1[0] == 1 and list(m4) == [1, 1, 0, 0]


def test_table_seed_mean_and_not_computable():
    ids = list("abcdef")
    y = np.array([1, 1, 0, 0, 0, 1])
    s1 = np.array([.9, .8, .1, .2, .3, .7])
    rows = ra.table(ids, y, np.ones(6, bool), {"M": [s1, 1 - s1], "R": s1}, "all")
    d = {r["model"]: r["AUROC"] for r in rows}
    assert d["R"] == 1.0 and abs(d["M"] - 0.5) < 1e-9
    rows = ra.table(ids, y, y == 1, {"R": s1}, "pos only")
    assert rows[0]["AUROC"] == "not computable" and rows[0]["n_neg"] == 0


def test_cascade_stages_and_aurc():
    from matter.engine.core import Thresholds
    from test_engine import make
    th = Thresholds()
    th.theta[("rigid", "size", 0.5)] = 0.1
    assert ra.cascade([], th, 0.5, [], []) == "untracked"
    nan = make("v", "rigid", np.full(8, np.nan))
    assert ra.cascade([nan], th, 0.5, [], []) == "unobserved"
    liq = make("v", "liquid", np.ones(8))
    assert ra.cascade([liq], th, 0.5, [], []) == "no_theta"
    assert ra.cascade([make("v", "rigid", np.ones(8))], th, 0.5, [], []) == "consistent"
    # §12 (12/08): a trusted event is a violation even where the quantity has no θ or no values
    from matter.engine.core import Event
    ev = [Event("v", "obj#1", "liquid", "V1", 1.0, 1.5, 0.0, 3.0, 0.9, "discrete")]
    assert ra.cascade([liq], th, 0.5, ev, []) == "violation"
    assert ra.cascade([nan], th, 0.5, ev, []) == "violation"
    weak = [Event("v", "obj#1", "liquid", "V1", 1.0, 1.5, 0.0, 3.0, 0.1, "discrete")]
    assert ra.cascade([liq], th, 0.5, weak, []) == "no_theta"
    c = pd.DataFrame(dict(coverage=[0.2, 0.6, 1.0], risk=[0.1, 0.2, 0.3]))
    assert abs(ra.aurc(c) - 0.2) < 1e-9


def test_indicator_verdicts_consistent_only_when_judged():
    from matter.engine.core import Thresholds
    from test_engine import make
    th = Thresholds()
    th.theta[("rigid", "size", 0.5)] = 0.1
    rig = make("v", "rigid", np.ones(12))
    liq = make("v", "liquid", np.ones(12))
    gone = make("v", "rigid", np.full(12, np.nan))
    gone.obj = "box#2"
    rows = {(r["obj"], r["indicator"]): r for r in ra.indicator_verdicts([rig, liq, gone], th, 0.5, [], 0.5)}
    q = lambda o: rows[(o.obj, o.proxy)]
    assert q(rig)["verdict"] == "consistent" and q(rig)["stage"] == "judged"
    assert q(liq)["verdict"] == "unknown" and q(liq)["stage"] == "no_theta"
    assert q(gone)["verdict"] == "unknown" and q(gone)["stage"] == "not_observed"
    assert rows[(rig.obj, "existence")]["verdict"] == "consistent"


def test_llm_material_strata_keep_all_negatives():
    ids = list("abcdef")
    y = np.array([1, 1, 0, 0, 0, 0])
    sub = np.array(["P", "P", "HN", "HN", "CN", "CN"])
    labs = [["rigid"], ["liquid"], [""], [""], [""], [""]]
    sel = np.array([x != "P" or "rigid" in l for x, l in zip(sub, labs)])
    rows = ra.table(ids, y, sel, {"R": np.array([.9, .1, .2, .3, .4, .5])}, "P material (LLM label): rigid")
    assert rows[0]["n_pos"] == 1 and rows[0]["n_neg"] == 4 and rows[0]["AUROC"] == 1.0


def test_cascade_counts_within_video_tolerance_as_judged():
    """v2 (prereg §14): a liquid without dataset θ is judged (consistent) when the within-video tolerance applies
    and has enough quiet windows; with too few windows it stays no_theta."""
    from matter.engine.core import Thresholds
    from test_engine import make
    th = Thresholds()
    th.theta[("rigid", "size", 0.5)] = 0.1
    long_liq = make("v", "liquid", np.full(32, 0.5))
    short_liq = make("v", "liquid", np.full(6, 0.5))
    assert ra.cascade([long_liq], th, 0.5, [], []) == "no_theta"            # v1: switch off
    th.self_k = {0.5: 2.0, 1.5: 2.0}
    assert ra.cascade([long_liq], th, 0.5, [], []) == "consistent"
    assert ra.cascade([short_liq], th, 0.5, [], []) == "no_theta"
    st = {r["indicator"]: r["stage"] for r in ra.indicator_verdicts([long_liq], th, 0.5, [], 0.5)}
    assert st["level"] == "judged"
