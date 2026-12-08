"""Liquid v2 adoption check (prereg §14, 12/08), on val only.

v2 becomes the main setting iff the v2 main model (M4 or M4-late, whichever has the higher val E3 AUROC on
"all", prereg §12) reaches (a) the v1 main model's val E3 AUROC on "all" and (b) v1 M4's AUROC on
"P material (LLM label): liquid". The registered values are 0.6662 and 0.672; they are recomputed here from the v1
table and must agree with them to 3 decimals, otherwise the script stops (a wrong v1 table would be compared).

  python scripts/32_adopt_v2.py $S <v2 tokens incl. paths.work=./work_v2>      # run_v2.sh does this
"""
import pandas as pd
from pathlib import Path
from _common import parser, setup, wd

REGISTERED = {"v1_main_all": 0.6662, "v1_M4_liquid": 0.672}
LIQ = "P material (LLM label): liquid"

p = parser(__doc__)
p.add_argument("--v1-table", default="work/results/registered_auroc_val_cf.csv")
a, cfg = setup(p)


def val(T: pd.DataFrame, model: str, stratum: str) -> float:
    r = T[(T.model == model) & (T.stratum == stratum)]
    if len(r) != 1:
        raise SystemExit(f"{model} / {stratum}: {len(r)} rows in the table")
    return float(pd.to_numeric(r.AUROC, errors="coerce").iloc[0])


def main_model(T: pd.DataFrame) -> str:
    a4, al = val(T, "M4", "all"), val(T, "M4-late", "all")
    return "M4-late" if al > a4 else "M4"                       # prereg §12: ties keep M4


def decide(T1: pd.DataFrame, T2: pd.DataFrame) -> dict:
    m1, m2 = main_model(T1), main_model(T2)
    ref = {"v1_main_all": val(T1, m1, "all"), "v1_M4_liquid": val(T1, "M4", LIQ)}
    for k, v in ref.items():
        if abs(round(v, 3) - round(REGISTERED[k], 3)) > 1e-9:
            raise SystemExit(f"v1 table gives {k} = {v:.4f}, registered {REGISTERED[k]}: wrong v1 table?")
    all2, liq2 = val(T2, m2, "all"), val(T2, m2, LIQ)
    ok_a, ok_b = all2 >= ref["v1_main_all"], liq2 >= ref["v1_M4_liquid"]
    return dict(v1_main=m1, v2_main=m2, v1_main_all=ref["v1_main_all"], v2_main_all=all2, pass_all=ok_a,
                v1_M4_liquid=ref["v1_M4_liquid"], v2_main_liquid=liq2, pass_liquid=ok_b,
                decision="v2 main" if (ok_a and ok_b) else "v1 main, v2 supplementary")


if __name__ == "__main__":
    T1 = pd.read_csv(a.v1_table)
    R = wd(cfg, "results")
    T2 = pd.read_csv(R / "registered_auroc_val_cf.csv")
    if Path(a.v1_table).resolve() == (R / "registered_auroc_val_cf.csv").resolve():
        raise SystemExit("v1 and v2 tables are the same file: pass paths.work=./work_v2")
    d = decide(T1, T2)
    pd.DataFrame([d]).to_csv(R / "v2_adoption.csv", index=False)
    for k, v in d.items():
        print(f"{k:16s} {v:.4f}" if isinstance(v, float) else f"{k:16s} {v}")
