import importlib.util
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("sp", ROOT / "scripts" / "41_scene_pairs.py")
sp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sp)


def test_candidates_pair_rigid_existence_positives_with_same_scene_negatives():
    V = pd.DataFrame(dict(
        video_id=["p1", "p2", "p3", "c1", "h1", "c9"], filename=list("abcdef"), model=list("ABCDEF"),
        scene=["s1", "s1", "s2", "s1", "s1", "s9"], split="val",
        subset=["P", "P", "P", "CN", "HN", "CN"],
        materials_llm=["rigid", "liquid", "rigid", "", "", ""],
        patterns_llm=["V1", "V2", "V3", "", "", ""]))
    C = sp.candidates(V)
    assert set(zip(C.video_id_pos, C.video_id_neg, C.neg_kind)) == {("p1", "c1", "CN"), ("p1", "h1", "HN")}
    assert set(C.scene) == {"s1"}


def test_v1_vs_v1b_case_counts():
    spec2 = importlib.util.spec_from_file_location("vc", ROOT / "scripts" / "43_v1_vs_v1b_cases.py")
    vc = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(vc)
    base = dict(processed=True, human_pattern="V2")
    A = pd.DataFrame([dict(no=1, video_id="a", human="Y", verdict="violation", **{"time_any_0.5": True}, **base),
                      dict(no=2, video_id="b", human="Y", verdict="consistent", **{"time_any_0.5": False}, **base),
                      dict(no=3, video_id="c", human="N", verdict="violation", **{"time_any_0.5": None}, **base)])
    B = A.copy()
    B.loc[0, "time_any_0.5"] = False                 # v1b lost a hit
    B.loc[1, "time_any_0.5"] = True                  # v1b fixed a miss
    B.loc[2, "verdict"] = "unobserved"               # false alarm removed
    T, _ = vc.compare(A, B)
    d = {(g, o): n for g, o, n in T.itertuples(index=False)}
    assert d[("human Y, V1/V2 with a time", "lost by v1b (v1 hit)")] == 1
    assert d[("human Y, V1/V2 with a time", "fixed by v1b (v1 missed)")] == 1
    assert d[("human N videos", "false alarm removed by v1b")] == 1
