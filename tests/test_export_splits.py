import importlib.util
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("ex", ROOT / "scripts" / "23_export_splits.py")
ex = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ex)


def test_export_keeps_ids_and_labels_only():
    V = pd.DataFrame(dict(video_id=["a", "b", "c"], filename=["fa", "fb", "fc"], scene=["s1", "s1", "s2"],
                          model=["m"] * 3, view=["ego"] * 3, subset=["P", "CN", "HN"], split=["train", "test", "val"],
                          caption=["secret"] * 3, explanation=["expert"] * 3))
    T = ex.export(V, series_ids={"a"}, raw_ids={"a", "b"})
    assert "caption" not in T.columns and "explanation" not in T.columns
    r = T.set_index("video_id")
    assert r.loc["a", "processed"] and not r.loc["a", "extraction_failed"]
    assert r.loc["b", "extraction_failed"] and not r.loc["c", "processed"]
