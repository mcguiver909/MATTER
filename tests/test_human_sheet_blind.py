import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_oracle_table import load  # noqa: E402


def test_kappa():
    M = load("66_pilot_human_eval.py")
    assert M.cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1.0
    assert abs(M.cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"])) < 1e-9


def test_annotator_columns_are_blind():
    src = (Path(__file__).resolve().parents[1] / "scripts" / "63_pilot_sheet.py").read_text()
    block = src[src.index("    A = pd.DataFrame(dict("):src.index("    B = A.sample(")]
    for word in ("stratum", "subset", "generator", "model", "label", "cause=sheet", "score"):
        assert word not in block, word
