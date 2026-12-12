"""Shortcut and control checks of the GT-time-conditioned table (T10; read-only on oracle_<split>.pkl).

  python scripts/71_oracle_checks.py $S --split dev

Every AUROC is violation (1) vs the named control. An AUROC far from 0.5 in EITHER direction is a shortcut. Learned
checks are L2-logistic, 5 scene folds, out-of-fold. Writes <work>/pilot/oracle/checks.md and checks.json.
"""
from __future__ import annotations
import json

import numpy as np
import pandas as pd

from _common import parser, setup, md_table  # noqa: E402
from matter.config import work_dir  # noqa: E402
from matter.context import ORACLE_MISSING_BITS  # noqa: E402
from matter.pilot import PilotModel, auroc, stratum_mask, ORACLE_STRATA  # noqa: E402


def oof_auroc(d: pd.DataFrame, feats: list[str], folds: int = 5, seed: int = 0) -> float:
    sc = np.array(sorted(d.scene.unique())); np.random.default_rng(seed).shuffle(sc)
    s = np.full(len(d), np.nan)
    for part in np.array_split(sc, folds):
        m = d.scene.isin(set(part)).values
        s[m] = PilotModel("supervised", feats, normal_set="cn+p").fit(d[~m], d.label.values[~m]).score(d[m])
    return auroc(d.label.values == "violation", s)


def main():
    p = parser("oracle table checks")
    p.add_argument("--split", default="dev")
    p.add_argument("--table", default="oracle", help="oracle | oracle_matched")
    a, cfg = setup(p)
    df = pd.read_pickle(work_dir(cfg, "pilot") / f"{a.table}_{a.split}.pkl")
    assert not (df.split == "test").any()
    n_drop = df.ref_missing.eq(1).groupby(df.label).sum().to_dict()
    df = df[df.ref_missing == 0].reset_index(drop=True)
    for m in sorted(df.model.unique()):
        df[f"gen_{m}"] = (df.model == m).astype(float)
    df["dir_v"] = (df.direction == "vanish").astype(float)
    df["frame_grid"] = np.abs(df.t * 2 - np.round(df.t * 2)) / 2          # distance of t* to the 0.5 s grid
    gens = [c for c in df if c.startswith("gen_")]
    viol = df.label == "violation"
    L = ["# GT-time-conditioned table: shortcut and control checks", "", f"rows without a reference frame (dropped): {n_drop}", "",
         "| rows | n | scenes | transition within 0.5 s | no_transition (+-1 s) | ambiguous |", "|---|---|---|---|---|---|"]
    groups = {"violation": viol, **{t: df.neg_type == t for t in ("cn_hard", "cn_change", "cn_easy", "p_weak")}}
    for k, m in groups.items():
        d = df[m]
        L.append(f"| {k} | {len(d)} | {d.scene.nunique()} | {d.transition_within_0_5s.mean():.3f} | {d.no_transition.mean():.3f} | {d.ambiguous.mean():.3f} |")
    res = {}
    L += ["", "## AUROC of nuisance variables alone", "| control | transition_within_0_5s | missing bits | direction | generator | t* | distance of t* to 0.5 s grid | area_ref | n_same_noun_alive |",
          "|---|---|---|---|---|---|---|---|---|"]
    for t in ("cn_hard", "cn_easy", "p_weak"):
        d = df[viol | (df.neg_type == t)].reset_index(drop=True)
        y = d.label.values == "violation"
        r = dict(transition=auroc(y, d.transition_within_0_5s), missing=oof_auroc(d, ORACLE_MISSING_BITS), direction=oof_auroc(d, ["dir_v"]),
                 generator=oof_auroc(d, gens), time=auroc(y, d.t), grid=auroc(y, d.frame_grid), area=auroc(y, d.area_ref), same=auroc(y, d.n_same_noun_alive))
        res[t] = r
        L.append(f"| {t} | " + " | ".join(f"{x:.3f}" for x in r.values()) + " |")
    df["is_vanish"] = df.dir_v
    L += ["", "## inside the transition strata (MAIN comparison: T = transition within +-0.5 s vs cn_hard, N = no transition vs cn_change; Neasy = N vs cn_easy)",
          "`transition +-0.5 s` is the stratifying variable: 0.5 = the 0.913 shortcut is gone. area_ratio / box_jump: 0.5 expected in N by construction.", "",
          "| stratum | violations (scenes) | controls (scenes) | transition +-0.5 s | no_transition +-1 s | missing bits | direction, run / gap length | direction | generator | t* | area_ref | n_same_noun_alive | area_ratio_post_pre | box_jump |",
          "|" + "---|" * 14]
    for name in ORACLE_STRATA:
        d = df[stratum_mask(df, name)].reset_index(drop=True); y = d.label.values == "violation"
        r = dict(transition=auroc(y, d.transition_within_0_5s), no_transition_1s=auroc(y, d.no_transition), missing=oof_auroc(d, ORACLE_MISSING_BITS),
                 type_len=oof_auroc(d, ["is_vanish", "run_len_ref_s", "gap_len_ref_s"]), direction=oof_auroc(d, ["dir_v"]), generator=oof_auroc(d, gens),
                 time=auroc(y, d.t), area=auroc(y, d.area_ref), same=auroc(y, d.n_same_noun_alive), area_ratio=auroc(y, d.area_ratio_post_pre), box_jump=auroc(y, d.box_jump))
        res["stratum_" + name] = dict(n_viol=int(y.sum()), n_ctrl=int((~y).sum()), **r)
        L.append(f"| {name} | {int(y.sum())} ({d[y].scene.nunique()}) | {int((~y).sum())} ({d[~y].scene.nunique()}) | " + " | ".join(f"{x:.3f}" for x in r.values()) + " |")
    L += ["", "## stratum N: how much changes at all (what cn_change was matched to)",
          "| rows | area_missing | area_ratio q10 / q25 / q50 / q75 / q90 | box_missing | share box_jump = 0 | box_jump q90 |", "|---|---|---|---|---|---|"]
    n0 = df.transition_within_0_5s == 0
    for name, m in (("violation", n0 & viol), ("cn_change", df.neg_type == "cn_change"), ("cn_easy", n0 & (df.neg_type == "cn_easy"))):
        d = df[m]; q = d.loc[d.area_missing == 0, "area_ratio_post_pre"].quantile([.1, .25, .5, .75, .9]); bj = d.loc[d.box_missing == 0, "box_jump"]
        L.append(f"| {name} | {d.area_missing.mean():.3f} | " + " / ".join(f"{x:.3f}" for x in q) + f" | {d.box_missing.mean():.3f} | {(bj < 1e-6).mean():.3f} | {bj.quantile(.9):.4f} |")
    L += ["", "## distance from t* to the nearest visibility change is 0 by construction for cn_hard (base table only)", "Violations with a transition have expert times that are off by up to 0.5 s, so inside the "
          "transition stratum the windows of the two classes are not aligned in the same way. `oracle_matched` (70 --matched) gives the controls the same misalignment."]
    for col in ("model", "split"):
        L += ["", f"## rows by {col}", md_table(pd.crosstab(df[col], df.neg_type.where(~viol, "violation")))]
    hard = df[df.neg_type == "cn_hard"]
    L += ["", "## cn_hard heuristic cause x direction", md_table(pd.crosstab(hard.cause, hard.direction)), "",
          "violations by direction: " + str(df[viol].direction.value_counts().to_dict()),
          f"violations left without instance-ambiguous ones: {int((df[viol].ambiguous == 0).sum())} of {int(viol.sum())}", ""]
    out = work_dir(cfg, "pilot", a.table)
    (out / "checks.md").write_text("\n".join(L), encoding="utf-8")
    (out / "checks.json").write_text(json.dumps(res, indent=1))
    print("\n".join(L)); print("wrote", out / "checks.md")


if __name__ == "__main__":
    main()
