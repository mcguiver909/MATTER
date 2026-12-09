"""prereg §17 (12/09): per-candidate crop check, minimum run and check window for V1 / V2 candidates."""
import numpy as np
from matter.measure.existence import detect_transitions
from matter.engine.rules import VARIANTS, FAMILY, run_objects

FPS, T = 8, 48                                    # 6 s at 8 fps
BOX = np.tile([0.4, 0.4, 0.1, 0.1], (T, 1)).astype(float)
Z = np.zeros(T)


def _p(on):
    p = np.zeros(T, bool)
    for a, b in on:
        p[a:b] = True
    return p


def _run(p, **kw):
    return detect_transitions(p, FPS, BOX, np.zeros(T, bool), Z, persistent_s=1.0, **kw)


def test_v1_behaviour_is_unchanged_by_default():
    tr = _run(_p([(0, 20)]))
    assert len(tr) == 1 and tr[0].verified and tr[0].c_meas == 1.0      # v1: no crop score -> verified, C = 1


def test_unchecked_candidate_is_not_verified():
    p = _p([(0, 20)])
    assert _run(p, checked_keys=set())[0].reason == "unchecked"
    tr = _run(p, checked_keys={("vanish", 20)})
    assert tr[0].verified
    assert _run(p, checked_keys={("vanish", 21)})[0].verified             # ±1 frame tolerance
    assert not _run(p, checked_keys={("appear", 20)})[0].verified         # the kind must match


def test_one_frame_appearance_cannot_make_an_event():
    p = _p([(20, 21)])                                                     # a single flickering mask
    keys = {("appear", 20), ("vanish", 21)}
    tr = _run(p, checked_keys=keys, min_run=4, min_obs=4)
    assert all(not x.verified for x in tr) and {x.reason for x in tr} == {"short_run"}
    tr = _run(_p([(20, 30)]), checked_keys=keys | {("vanish", 30)}, min_run=4, min_obs=4)
    assert [x.kind for x in tr if x.verified] == ["appear", "vanish"]


def test_appearance_at_the_start_has_no_check_window():
    tr = _run(_p([(1, 30)]), checked_keys={("appear", 1)}, min_run=4, min_obs=4)
    a = [x for x in tr if x.kind == "appear"][0]
    assert not a.verified and a.reason == "truncated"                     # 1 frame before is not a check window
    tr = _run(_p([(1, 30)]), checked_keys={("appear", 1)})
    assert [x for x in tr if x.kind == "appear"][0].verified              # v1 accepted it


def test_vanish_near_the_end_is_truncated_but_transient_gap_is_kept():
    tr = _run(_p([(0, 46)]), checked_keys={("vanish", 46)}, min_run=4, min_obs=4)
    assert tr[0].reason == "truncated"
    tr = _run(_p([(0, 20), (23, 40)]), checked_keys={("vanish", 20), ("appear", 23), ("vanish", 40)}, min_run=4,
              min_obs=4)
    v = [x for x in tr if x.kind == "vanish" and x.t_index == 19][0]
    assert v.transient and v.verified                                     # the 3-frame gap is its own window


def test_r_exist_keeps_only_existence_events():
    assert VARIANTS["R-exist"]["exist_only"] and FAMILY["R-exist"] == "mat"
    from matter.config import load_config
    from matter.engine.core import Thresholds
    from test_engine import make
    from matter.engine.series import Disc
    cfg = load_config()
    th = Thresholds()
    th.theta[("rigid", "size", 0.5)] = 0.01
    th.theta[("rigid", "size", 1.5)] = 0.01
    th.disc_rate[("rigid", "vanish")] = (0, 100)
    q = np.ones(32)
    q[16:] = 0.5                                                           # a size drop (continuous V1)
    s = make("v", "rigid", q)
    s.disc.append(Disc("vanish", 3.0, 4.0, True, False, 1.0))
    full = run_objects([s], th, cfg, "R-full")[0]
    ex = run_objects([s], th, cfg, "R-exist")[0]
    assert any(e.source == "continuous" for e in full)
    assert ex and all(e.source == "discrete" and e.pattern in ("V1", "V2") for e in ex)
