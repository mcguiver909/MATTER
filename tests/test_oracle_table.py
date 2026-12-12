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
    for m in M.ORACLE_MODELS:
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
