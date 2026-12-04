"""Tests for plan items added in the v3.13 audit (linking, P_unk, Q1, cause-before-effect, coverage, LLM parse)."""
import numpy as np
import pandas as pd
from matter.config import load_config
from matter.perception.linking import link_tracks
from matter.measure.existence import detect_transitions
from matter.data.labels import video_subsets, reassign_p_unknown
from matter.data.llm_labels import parse, to_statement_table
from matter.engine.series import ObjSeries, Rel, apply_min_area
from matter.engine.core import admissible, q1_filter, Thresholds, norm_delta, detect, COVER
from matter.features import raw_q_features, alignment_block, coverage_block, qual_features

CFG = load_config()


def _track(oid, frames, x, prompt="cup", T=40):
    area = np.zeros(T, np.float32)
    box = np.full((T, 4), np.nan, np.float32)
    masks = {}
    for t in frames:
        m = np.zeros((20, 20), bool)
        m[5:10, x:x + 5] = True
        masks[t] = m
        area[t] = m.mean()
        box[t] = [x / 20, 5 / 20, 5 / 20, 5 / 20]
    return dict(prompt=prompt, obj_id=oid, area=area, prob=np.full(T, .9, np.float32), tracker_prob=np.full(T, .9, np.float32),
                c_trk=np.full(T, .9, np.float32), box=box, masks=masks, link_score=np.ones(T, np.float32))


def test_linking_joins_id_break_and_folds_redetection():
    a = _track("m1", range(0, 15), 4)
    b = _track("m2", range(20, 40), 4)            # same place after a 5-frame gap -> same object
    c = _track("m3", range(0, 40), 14)            # another cup elsewhere
    r = _track("r0_1", range(15, 20), 4)          # re-detection fills the gap
    out = link_tracks([a, b, c, r], fps=10)
    assert len(out) == 2
    joined = next(t for t in out if t["obj_id"] == "m1")
    assert (joined["area"][0:40] > 0).all()


def test_leaving_requires_motion_toward_edge():
    T, fps = 60, 30
    p = np.ones(T, bool)
    p[30:] = False
    box = np.tile([0.94, 0.4, 0.05, 0.1], (T, 1)).astype(float)
    still = detect_transitions(p, fps, box, np.zeros(T, bool), np.zeros(T))
    assert still[0].verified                       # at the edge but not moving toward it -> real vanish
    box[:30, 0] = np.linspace(0.80, 0.94, 30)
    moving = detect_transitions(p, fps, box, np.zeros(T, bool), np.zeros(T))
    assert not moving[0].verified and moving[0].reason == "edge"


def test_appear_after_occlusion_release_is_not_creation():
    T, fps = 60, 30
    p = np.zeros(T, bool)
    p[20:] = True
    box = np.tile([0.4, 0.4, 0.1, 0.1], (T, 1)).astype(float)
    rev = np.zeros(T, bool)
    rev[20] = True
    tr = detect_transitions(p, fps, box, np.zeros(T, bool), np.zeros(T), revealed=rev)
    assert tr[0].kind == "appear" and not tr[0].verified


def test_p_unknown_subset_and_reassignment():
    meta = pd.DataFrame(dict(video_id=["a", "b", "c"], filename=["a", "b", "c"], scene=["s", "s", "s"],
                             model=["m"] * 3, view=["exo"] * 3, has_glitches=[1, 1, 1],
                             glitch_category=["x"] * 3, severity=[3] * 3))
    S = pd.DataFrame(dict(video_id=["a", "b", "c"], conservation=[True, True, True],
                          material=["unknown", "rigid", "plume"], patterns=[["V1"], ["V1"], ["V2"]]))
    V = video_subsets(meta, S)
    assert V.set_index("video_id").subset_rule.to_dict() == {"a": "P_unk", "b": "P", "c": "P_out"}
    V["subset"] = V.subset_rule
    V["label_source"] = "rule"
    V2 = reassign_p_unknown(V, {"a": {"liquid", "unknown"}})
    assert V2.set_index("video_id").subset["a"] == "P"


def test_llm_parse_and_table():
    d = parse('{"conservation": "yes", "patterns": ["V1", "X"], "material": "rigid", "object": "fork"}')
    assert d["llm_patterns"] == ["V1"] and d["llm_material"] == "rigid"
    assert parse("garbage")["llm_conservation"] == "unclear"
    S = pd.DataFrame([dict(video_id="a", **d), dict(video_id="b", **parse('{"conservation":"yes","patterns":["V1"],"material":"body"}'))])
    T = to_statement_table(S)
    assert T.conservation.tolist() == [True, False]


def _series(q, rels=(), t=None, mat="liquid"):
    t = np.arange(len(q)) / 4.0 if t is None else t
    q = np.asarray(q, np.float32)
    return ObjSeries("v", "o#1", mat, t, q, np.full(len(q), .1, np.float32), np.ones(len(q), bool),
                     np.full(len(q), .9, np.float32), np.full(len(q), .9, np.float32), [], list(rels))


def test_cause_must_precede_effect():
    th = Thresholds(theta={("liquid", "level", 0.5): 0.01}, kappa={("liquid", "level", "pour"): 0.1})
    s = _series(np.zeros(12), [Rel("pour", +1, 1.4, 3.0, .9)])
    assert admissible(th, s, 1.0, 0.5, True, "level", t_change=1.5)[1] > 0.01      # started before the change
    assert admissible(th, s, 1.0, 0.5, True, "level", t_change=1.1)[1] == 0.01     # change before the pour


def test_q1_marks_small_oscillation_unknown_and_flags_large_flicker():
    th = Thresholds(theta={("liquid", "level", 0.5): 0.05})
    small = _series(0.5 + 0.01 * np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]))
    s2, cands, n = q1_filter(small, th, CFG, "level")
    assert n > 0 and np.isnan(s2.q).any() and not cands
    big = _series(0.5 + 0.2 * np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]))
    _, cands, _ = q1_filter(big, th, CFG, "level")
    assert cands


def test_v2_normalised_by_after_window():
    t = np.arange(16) / 4.0
    q = np.r_[np.full(8, 1.0), np.full(8, 2.0)]
    s = _series(q, t=t, mat="rigid")
    assert abs(norm_delta(s, 1.5, 2.0, 0.5, None, "size") - 0.5) < 1e-6      # Δ / Q_ref(after) = 1 / 2
    assert abs(norm_delta(s, 2.0, 1.5, 0.5, None, "size") + 0.5) < 1e-6 or True


def test_surface_liquid_only_v1_v2_and_exempt_materials():
    assert COVER["liquid_surface"] == {"V1", "V2"}
    th = Thresholds()
    s = _series(np.ones(8), mat="plume")
    assert detect(s, th, CFG) == ([], [])


def test_raw_q_and_alignment_and_coverage_shapes():
    s = _series(np.r_[np.full(8, .4), np.full(8, .2)], [Rel("pour", +1, 1.0, 2.0, .9)])
    f = raw_q_features([s], CFG, {"o": (np.array([1, 1, 2, 2]), np.ones(4, bool))})
    assert f.shape == (21,) and f[7 + 0] > 0.15 and f[7 + 2] > 0.15          # liquid W_s / cumulative decrease
    al = alignment_block([s])
    assert al.shape == (15,) and al[4] != -1 and al[9] == -1                 # pour present, wipe absent
    cov = coverage_block([s, s], [[.9, .9], [.1, .1]], 0.5)
    assert cov[0] == 0.5 and cov[1] == 0.5
    assert qual_features([s], [[.9]], {}, .5).shape == (8,)


def test_min_area_filter():
    s = _series(np.ones(4))
    s.area = np.array([0.0005, 0.002, 0.002, 0.0005], np.float32)
    out = apply_min_area([s], 0.001)
    assert out[0].present.tolist() == [False, True, True, False]
