"""Physion-Eval-RAVE helpers (prereg §19). V1 = vanish, V2 = appear."""
import numpy as np
import pandas as pd
import pytest
from matter.engine.core import Event
from matter.engine.series import Disc
from matter.eval.rave import (pattern_list, rave_mask, parse_times, norm_noun, statement_nouns, gt_from_statements,
                              gt_from_events_csv, top_event, has_violation, unverified_track_time, time_hits, abs_err,
                              matched_gt, object_match, load_synonyms, chance_hits, scene_boot_mean_diff, threshold_at,
                              recall_at_fpr, matched_detection, windows, sw_predict)


def ev(pattern="V1", t=2.0, Z=3.0, C=0.9, source="discrete", obj="spoon#1"):
    return Event("v", obj, "rigid", pattern, t, t, 0.0, Z, C, source)


def test_rave_mask():
    V = pd.DataFrame(dict(subset=["P", "P", "P", "HN", "P", "P"],
                          materials_llm=["rigid", "liquid", "rigid|liquid", "rigid", None, "rigid"],
                          patterns_llm=["V2", "V1", "V1|V4", "V1", "V1", "V4"]))
    assert rave_mask(V).tolist() == [True, False, True, False, False, False]
    assert not rave_mask(V.drop(columns="patterns_llm")).any()


@pytest.mark.parametrize("s,want", [
    ("the spoon disappears out of thin air at 1.1s", [(1.1, 1.1)]),
    ("Physical behavior (1.8s-5.8s, the bubble expands", [(1.8, 5.8)]),
    ("the fire intensifies between 3.8s and 5s", [(3.8, 5.0)]),
    ("from 0 to 2 seconds a cube appears", [(0.0, 2.0)]),
    ("appears at 0.7s and shrinks at 1.6 seconds", [(0.7, 0.7), (1.6, 1.6)]),
    ("0.5–1.2 s: a ball vanishes; at 45s nothing", [(0.5, 1.2)]),
    ("no time here", []),
])
def test_parse_times(s, want):
    assert parse_times(s) == want


def test_nouns_and_object_match(tmp_path):
    assert norm_noun("Cups") == "cup" and norm_noun("boxes") == "box" and norm_noun("glass") == "glass"
    assert norm_noun("berries") == "berry"
    n = statement_nouns("two red balls and a mug vanish", "red ball")
    assert {"ball", "mug"} <= n
    assert object_match("ball#2", n) and not object_match("cup#1", n)
    f = tmp_path / "syn.yaml"
    f.write_text("cup: [mug, glass]\nball: [sphere]\n")
    syn = load_synonyms(f)
    assert object_match("cup#1", n, syn) and not object_match("plate#1", n, syn)


def test_ground_truth_from_statements_and_csv():
    S = pd.DataFrame(dict(video_id=["a", "a", "b", "c", "d"],
                          statement=["the cup vanishes at 1.0s", "a block appears between 2s and 3s",
                                     "water rises at 2s", "no time, the cup vanishes", "the box shrinks at 1s"],
                          llm_conservation=["yes", "yes", "yes", "yes", "yes"],
                          llm_material=["rigid", "rigid", "liquid", "rigid", "rigid"],
                          llm_patterns=[["V1"], ["V2", "V4"], ["V2"], ["V1"], ["V4"]],
                          llm_object=["cup", "block", "water", "cup", "box"]))
    S.at[1, "llm_patterns"] = np.array(["V2", "V4"])          # stored as a numpy array in some pickles
    G = gt_from_statements(S, ["a", "b", "c", "d"])
    assert set(G) == {"a"} and len(G["a"]) == 2
    assert G["a"][0][:3] == (1.0, 1.0, frozenset({"V1"})) and "cup" in G["a"][0][3]
    assert G["a"][1][:3] == (2.0, 3.0, frozenset({"V2"}))
    g = pd.DataFrame(dict(video_id=["a", "b"], t=[1.0, np.nan], pattern=["V2", "V1"], material=["rigid", "rigid"],
                          obj_cat=[np.nan, "cup"]))
    C = gt_from_events_csv(g, ["a", "b"])
    assert C == {"a": [(1.0, 1.0, frozenset({"V2"}), frozenset())]}


def test_top_event_and_unverified_baseline():
    es = [ev(Z=2.0, t=1.0), ev(Z=5.0, t=3.0, C=0.1),          # untrusted (C below tau)
          ev(Z=4.0, t=2.5, source="continuous", pattern="V3"),  # not an existence event
          ev(Z=3.0, t=4.0), ev(Z=3.0, t=0.5, C=0.95)]
    e = top_event(es, 0.5)
    assert e.t == 0.5 and e.Z == 3.0                            # tie on Z -> larger C
    assert top_event([ev(C=0.1)], 0.5) is None
    assert has_violation([ev(source="continuous", pattern="V3")], 0.5, exist_only=False)
    assert not has_violation([ev(source="continuous", pattern="V3")], 0.5, exist_only=True)

    class O:
        def __init__(self, obj, disc):
            self.obj, self.disc = obj, disc
    objs = [O("hand#1", [Disc("vanish", 0.2, 0.2, False, False, 0.0)]),
            O("cup#1", [Disc("appear", 1.5, 1.5, False, True, 0.0), Disc("count_up", 0.4, 0.4, True, False, 0.0)]),
            O("ball#1", [Disc("vanish", 2.0, 2.0, True, False, 0.0)])]
    assert unverified_track_time(objs) == 1.5                   # tools and count changes ignored, verified or not
    assert np.isnan(unverified_track_time([]))


def test_time_hits_with_intervals_and_misses():
    G = [[(2.0, 2.0, {"V1"}, frozenset({"spoon"}))], [(1.0, 1.0, {"V2"}, frozenset()), (4.0, 5.0, {"V1"}, frozenset())],
         [(3.0, 3.0, {"V1"}, frozenset())]]
    p = np.array([2.4, 5.8, np.nan])
    assert time_hits(p, G, 0.5).tolist() == [1, 0, 0]
    assert time_hits(p, G, 1.0).tolist() == [1, 1, 0]           # 5.8 is 0.8 s after the interval 4-5 s
    assert np.allclose(abs_err(p, G)[:2], [0.4, 0.8]) and np.isnan(abs_err(p, G)[2])
    assert time_hits(np.array([4.5]), [G[1]], 0.0).tolist() == [1]   # inside an interval
    assert "spoon" in matched_gt(2.4, G[0], 0.5)[3] and matched_gt(2.6, G[0], 0.5) is None


def test_chance_is_low_when_times_are_specific():
    G = [[(float(t), float(t), {"V1"}, frozenset())] for t in range(10)]
    p = np.arange(10, dtype=float)
    m, lo, hi = chance_hits(p, G, 0.5, n=300)
    assert time_hits(p, G, 0.5).mean() == 1.0 and m < 0.3 and lo <= m <= hi
    p2 = p.copy()
    p2[:5] = np.nan                                             # misses stay misses under the shuffle
    assert chance_hits(p2, G, 10.0, n=50)[0] == pytest.approx(0.5)


def test_scene_bootstrap_diff():
    est, lo, hi = scene_boot_mean_diff(np.ones(40), np.zeros(40), np.repeat(np.arange(10), 4), n_boot=200)
    assert est == 1.0 and lo == 1.0 and hi == 1.0


def test_detection_thresholds_from_val_reused_on_test():
    neg = np.arange(100, dtype=float)
    pos = np.array([50.5, 95.5, 99.5, 120.0])
    assert threshold_at(neg, 0.05) == 95 and recall_at_fpr(pos, neg, 0.05) == pytest.approx(0.75)
    assert recall_at_fpr(pos, neg, 0.0) == pytest.approx(0.5)  # above every negative
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(50), np.zeros(150)].astype(int)
    verdict = np.r_[np.ones(30), np.zeros(20), np.ones(15), np.zeros(135)].astype(bool)   # recall .6, fpr .1
    good = y * 3 + rng.normal(0, 1, len(y))
    rows, thr = matched_detection(verdict, {"M0": [good, good]}, y, np.arange(len(y)) // 4, n_boot=100)
    rows = {r["model"]: r for r in rows}
    assert rows["rule"]["recall"] == pytest.approx(0.6) and rows["rule"]["fpr"] == pytest.approx(0.1)
    assert rows["M0"]["fpr"] <= 0.1 + 1e-9 and rows["M0"]["recall"] > 0.8
    assert rows["M0"]["lo"] <= rows["M0"]["minus_rule"] <= rows["M0"]["hi"]
    # test: the val thresholds are applied unchanged, whatever the test negatives look like
    shifted = good + 10 * (y == 0)
    rows2, thr2 = matched_detection(verdict, {"M0": [shifted, shifted]}, y, np.arange(len(y)) // 4, thresholds=thr,
                                    n_boot=20)
    assert thr2 == thr and {r["model"]: r for r in rows2}["M0"]["fpr"] > 0.5


def test_windows_and_sw_predict():
    w = windows(3.0, 1.0, 0.25)
    assert w[0] == (0.0, 1.0) and w[-1] == (2.0, 3.0) and len(w) == 9
    assert windows(0.8, 1.0, 0.25) == [(0.0, 0.8)] and windows(np.nan, 1.0, 0.25) == []
    t0 = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    t1 = t0 + 1.0
    s = np.array([0.0, 0.1, 0.2, 3.0, 3.1])                     # jumps when the window end passes ~1.6 s
    assert sw_predict(t0, t1, s, "max") == pytest.approx(1.5)
    assert sw_predict(t0, t1, s, "jump") == pytest.approx((1.5 + 1.75) / 2)
    assert np.isnan(sw_predict(np.array([]), np.array([]), np.array([]), "max"))
    with pytest.raises(ValueError):
        sw_predict(t0, t1, s, "mean")


def test_pattern_list():
    assert pattern_list(None) == [] and pattern_list(float("nan")) == []
    assert pattern_list(np.array(["V1", "V2"])) == ["V1", "V2"] and pattern_list("V1|V4") == ["V1", "V4"]
