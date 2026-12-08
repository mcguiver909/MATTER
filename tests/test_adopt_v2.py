import importlib.util
import sys
from pathlib import Path
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _mod():
    sys.path.insert(0, str(ROOT / "scripts"))
    argv, sys.argv = sys.argv, ["32_adopt_v2.py"]
    try:
        spec = importlib.util.spec_from_file_location("adopt_v2", ROOT / "scripts/32_adopt_v2.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
    finally:
        sys.argv = argv
    return m


def _table(m4, late, m4_liq, late_liq):
    L = "P material (LLM label): liquid"
    return pd.DataFrame([dict(model="M4", stratum="all", AUROC=m4), dict(model="M4-late", stratum="all", AUROC=late),
                         dict(model="M4", stratum=L, AUROC=m4_liq), dict(model="M4-late", stratum=L, AUROC=late_liq),
                         dict(model="M0", stratum="all", AUROC=0.6)])


def test_decision_rules():
    m = _mod()
    v1 = _table(0.6662, 0.6642, 0.672, 0.66)
    assert m.decide(v1, _table(0.67, 0.66, 0.68, 0.5))["decision"] == "v2 main"
    d = m.decide(v1, _table(0.66, 0.67, 0.70, 0.671))            # v2 main = M4-late; its liquid is below 0.672
    assert d["v2_main"] == "M4-late" and not d["pass_liquid"] and d["decision"].startswith("v1 main")
    assert m.decide(v1, _table(0.666, 0.60, 0.70, 0.5))["decision"].startswith("v1 main")   # below 0.6662


def test_wrong_v1_table_stops():
    m = _mod()
    with pytest.raises(SystemExit):
        m.decide(_table(0.70, 0.60, 0.672, 0.6), _table(0.8, 0.7, 0.8, 0.7))
