import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))


def load(name):
    spec = importlib.util.spec_from_file_location(name.split(".")[0], ROOT / "scripts" / name)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def test_pick_track_uses_time_not_size():
    from test_context import synthetic_raw, CFG
    from matter.context import _prepare
    M = load("70_oracle_context.py")
    P = synthetic_raw(); E = _prepare(P, CFG)
    i = {(t["prompt"], t["obj_id"]): j for j, t in enumerate(P["tracks"])}
    assert M.pick_track(E, {"bowl"}, 10, "vanish", {}) == (i[("bowl", "m0")], 2)
    assert M.pick_track(E, {"bowl"}, 30, "appear", {}) == (i[("bowl", "m1")], 2)
    assert M.pick_track(E, {"bowl"}, 24, "vanish", {})[0] == i[("bowl", "m0")]
    assert M.pick_track(E, {"plate"}, 10, "vanish", {}) == (None, 0)
    assert M.pick_track(E, {"hand"}, 10, "vanish", {}) == (None, 0)            # explainers are never the target


def test_matched_sample_keeps_generator_direction_mix():
    M = load("70_oracle_context.py")
    rng = np.random.default_rng(0)
    pos = pd.DataFrame(dict(model=["a"] * 30 + ["b"] * 10, direction=["vanish"] * 10 + ["appear"] * 20 + ["vanish"] * 10))
    neg = pd.DataFrame(dict(model=rng.choice(["a", "b", "c"], 900), direction=rng.choice(["vanish", "appear"], 900)))
    out, r = M.matched_sample(neg, pos, 0)
    n = out.groupby(["model", "direction"]).size()
    assert r == 5 and n[("a", "vanish")] == 50 and n[("a", "appear")] == 100 and n[("b", "vanish")] == 50 and len(out) == 200
    both = pd.concat([pd.DataFrame(dict(video_id=np.arange(600), track=0, model="a", direction=d)) for d in ("vanish", "appear")])
    out, _ = M.matched_sample(both, pos[pos.model == "a"], 0, unique=["video_id", "track"])
    assert not out.duplicated(["video_id", "track"]).any()


def test_oracle_schema_has_no_label_columns():
    M = load("64_pilot_models.py")
    M.use_table("oracle")
    assert "type_len_only" in M.ORACLE_MODELS                              # nuisance baseline: may see the direction, by design
    for m in set(M.ORACLE_MODELS) - {"type_len_only"}:
        assert not set(M.feats_for(m)) & set(M.LABEL_COLS + ["is_D", "is_A", "kind"]), m
    M.CTX.update(table="candidates", feats=M.FEATURES, groups=M.GROUPS, bits=M.MISSING_BITS, history=M.HISTORY, sets=M.FEATURE_SETS)


def test_mlp_uses_cn_negatives_only_by_default():
    from test_pilot import fake_table
    from matter.context import FEATURES
    from matter.pilot import PilotModel
    df, _ = fake_table()
    only = df[(df.label == "violation") | (df.subset == "CN")].reset_index(drop=True)
    a = PilotModel("mlp", FEATURES).fit(df, df.label.values).score(df)
    b = PilotModel("mlp", FEATURES).fit(only, only.label.values).score(df)
    assert np.allclose(a, b, atol=1e-5)


def test_folds_cover_scenes_without_candidates():
    M = load("64_pilot_models.py")
    V = pd.DataFrame(dict(scene=[f"s{i}" for i in range(23)]))
    f = M.scene_folds(V, 5)
    assert set().union(*f) == set(V.scene) and sum(map(len, f)) == 23


def test_bootstrap_copies_are_distinct_videos():
    from matter.pilot import scene_bootstrap
    df = pd.DataFrame(dict(scene=["a", "a", "b"], video_id=["v1", "v1", "v2"]))

    def fn(d, s):
        n = {"a": 1, "b": 1, "c": 0}                                             # videos with rows per scene
        assert d.video_id.nunique() == sum(n[x] for x in d.attrs["picks"])
        return 1.0
    assert scene_bootstrap(df, np.zeros(3), fn, n=20, scenes=["a", "b", "c"], with_copies=True)[0] == 1.0


def change_tables(n_pos=60, n_pool=4000):
    rng = np.random.default_rng(1)

    def t(n, spread):
        miss = rng.random(n) < 0.2
        return pd.DataFrame(dict(video_id=rng.integers(0, 400, n).astype(str), noun_key=rng.choice(["cup", "egg"], n), t=rng.uniform(0, 8, n),
                                 model=rng.choice(["a", "b"], n), direction=rng.choice(["vanish", "appear"], n), area_missing=miss.astype(float), box_missing=0.0,
                                 area_ratio_post_pre=np.where(miss, 1.0, np.exp(rng.normal(0, spread, n))), box_jump=np.where(rng.random(n) < 0.7, 0.0, rng.exponential(0.01, n))))
    return t(n_pos, 0.4), t(n_pool, 0.15)


def test_cn_change_matches_the_violation_strata():
    from matter.pilot import auroc
    M = load("70_oracle_context.py")
    pos, pool = change_tables()
    out, short = M.sample_change(pool, pos, 0)
    want = M.change_cells(pos, pos).value_counts() * M.CHANGE_PER_POS
    got = out.cell.value_counts().reindex(want.index, fill_value=0)
    assert (got <= want).all() and len(out) + short == want.sum() and set(out.cell) <= set(want.index)
    assert len(out) >= 2 * len(pos)
    for _, g in out.groupby(["video_id", "noun_key"]):
        assert len(g) <= M.CHANGE_PER_KEY and (np.diff(np.sort(g.t)) >= M.CHANGE_GAP_S).all()
    y = np.r_[np.ones(len(pos)), np.zeros(len(out))]
    spread = lambda d: np.abs(np.log(d.area_ratio_post_pre)).to_numpy()
    raw = auroc(np.r_[np.ones(len(pos)), np.zeros(len(pool))], np.r_[spread(pos), spread(pool)])
    assert raw > 0.65 and abs(auroc(y, np.r_[spread(pos), spread(out)]) - 0.5) < 0.1


def test_strata_hold_the_transition_constant():
    from matter.pilot import auroc, oracle_metrics, stratum_mask
    rng = np.random.default_rng(0)
    df = pd.DataFrame(dict(label=["violation"] * 40 + ["normal"] * 160, neg_type=[""] * 40 + ["cn_hard"] * 40 + ["cn_change"] * 60 + ["cn_easy"] * 40 + ["p_weak"] * 20,
                           transition_within_0_5s=[1.0] * 10 + [0.0] * 30 + [1.0] * 40 + [0.0] * 60 + [1.0] * 10 + [0.0] * 30 + [0.0] * 20))
    s = 1 - df.transition_within_0_5s.to_numpy()                       # the shortcut itself as a score
    hard = df.label.eq("violation") | df.neg_type.eq("cn_hard")
    assert auroc(df.label[hard] == "violation", s[hard]) > 0.85
    m = oracle_metrics(df, s)
    assert m["auroc_T"] == m["auroc_N"] == m["auroc_Neasy"] == 0.5
    assert (m["n_viol_T"], m["n_ctrl_T"], m["n_viol_N"], m["n_ctrl_N"], m["n_ctrl_Neasy"]) == (10, 40, 30, 60, 30)
    for k in ("T", "N", "Neasy"):
        assert df.transition_within_0_5s[stratum_mask(df, k)].nunique() == 1
    assert np.isfinite(oracle_metrics(df, rng.normal(size=len(df)))["ap_T"])
