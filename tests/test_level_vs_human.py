import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("lh", ROOT / "scripts" / "24_level_vs_human.py")
lh = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lh)


def _marks():
    return pd.DataFrame(dict(
        wid=["W001", "W002", "W003", "W004", "W005", "W007"],
        readable=["Y", "Y", "N", None, "Y", "Y"], reason=["", "", "바닥이나 상단이 안 보임", "", "", ""],
        hH_a=[0.5, 0.6, None, None, None, 7.4], hH_b=[0.4, 1.2, None, None, None, 5.7], who="A"))


def test_clean_marks_excludes_zeroes_clips_and_drops_unmarked():
    m = lh.clean_marks(_marks(), {"W007"}, {"W005"})
    assert list(m.wid) == ["W001", "W002", "W003", "W005"]          # W004 unmarked, W007 excluded
    assert m.set_index("wid").loc["W002", "hH_b"] == 1.0              # clipped
    assert m.set_index("wid").loc["W005", "d_human"] == 0.0           # no water -> 0 at both ends
    assert abs(m.set_index("wid").loc["W001", "d_human"] + 0.1) < 1e-9


def test_metrics_and_adoption_rule():
    df = pd.DataFrame(dict(readable=["Y", "Y", "Y", "N", "N"], d_human=[-0.1, 0.0, 0.2, np.nan, np.nan],
                           d_code=[-0.12, np.nan, 0.25, 0.3, np.nan]))
    m = lh.metrics(df)
    assert m["recall_n"] == "2/3" and m["false_out_n"] == "1/2" and m["n_both"] == 2
    assert abs(m["med_abs_err"] - 0.035) < 1e-9
    better = dict(m, false_out=0.0, recall=m["recall"] - 0.04, med_abs_err=m["med_abs_err"])
    worse = dict(m, false_out=0.0, recall=m["recall"] - 0.10)
    assert lh.adoption(m, better) == "adopt" and lh.adoption(m, worse) == "keep_base"


def test_end_to_end_with_series_variant(tmp_path):
    from matter.engine.series import ObjSeries
    from matter.pipeline import save
    work = tmp_path / "work"
    t = np.arange(0, 2.0, 0.1)
    q = np.where(t < 1.0, 0.6, 0.3).astype(np.float32)
    z = np.ones_like(t, dtype=np.float32)
    ch = np.array(["abs" if x < 1.0 else "rel" for x in t], dtype=object)
    o = ObjSeries("v1", "water#1", "liquid", t, q, z, z > 0, z, z, chan=ch)
    save({"objs": [o]}, work / "series_new" / "v1.pkl")
    key = pd.DataFrame(dict(wid=["W001", "W002", "W003"], video_id="v1", video="vid1", obj="water#1",
                            t_a=[0.2, 0.5, 1.1], t_b=[0.7, 1.5, 1.6], q_a=[0.6, 0.6, 0.3], q_b=[0.6, 0.3, 0.3],
                            channel_a=["abs", "abs", "rel"], channel_b=["abs", "rel", "rel"], category="m"))
    (work / "level_windows").mkdir(parents=True)
    key.to_csv(work / "level_windows" / "windows_key.csv", index=False)
    marks = pd.DataFrame(dict(wid=["W001", "W002", "W003"], readable=["Y", "N", "Y"], reason="",
                              hH_a=[0.6, None, 0.3], hH_b=[0.6, None, 0.32], who="A"))
    mf = tmp_path / "marks.csv"
    marks.to_csv(mf, index=False, encoding="utf-8-sig")
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "24_level_vs_human.py"), "--marks", str(mf),
                        "--variant", "new=series_new", "--exclude", "", "--zero", "",
                        "--set", f"paths.work={work}"], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    S = pd.read_csv(work / "level_vs_human" / "summary.csv", index_col=0)
    assert S.loc["key", "false_out_n"] == "1/1" and S.loc["new", "false_out_n"] == "0/1"   # channel mix -> Unknown
    assert S.loc["new", "recall_n"] == "2/2" and S.loc["new", "vs_base"] == "adopt"
    Wn = pd.read_csv(work / "level_vs_human" / "windows.csv")
    assert Wn[(Wn.variant == "new") & (Wn.wid == "W002")].why_code.item() == "channel_mix"


def test_greedy_adoption_order_and_tokens():
    spec2 = importlib.util.spec_from_file_location("cm", ROOT / "scripts" / "27_choose_measure.py")
    cm = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(cm)
    res = {"m4": (0.8, 0.5, 0.03), "m4_M1": (0.8, 0.3, 0.03), "m4_M1_M3": (0.6, 0.2, 0.03),   # M3: recall -20pp
           "m4_M1_M2": (0.78, 0.1, 0.02)}
    seen = []

    def ev(name, toks):
        seen.append((name, tuple(toks)))
        r, f, e = res[name]
        return dict(recall=r, false_out=f, med_abs_err=e, recall_n="", false_out_n="", n_both=1, sign_agree=1)
    chosen, rows = cm.greedy(ev)
    assert [r["decision"] for r in rows] == ["base", "adopt", "keep_base", "adopt"]
    assert "measure.material_source=noun_table" in chosen and "measure.observability=true" in chosen
    assert "measure.occlusion_depth=true" not in chosen and "measure.material_source=clip" not in chosen
    assert seen[3][0] == "m4_M1_M2"
