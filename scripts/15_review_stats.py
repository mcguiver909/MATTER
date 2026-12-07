"""Label-review statistics. v3.14 default: --check (40-statement check of the LLM extraction): accuracy,
precision, recall, κ (human vs LLM) and the keyword rules' accuracy on the same items. The older 200-statement
and 60-video reviews (optional) are still supported:

Sentence review 200 (MATTER_보존검수_200_AI초안.xlsx):
  * human final label = A or B column (shared rows: agreed value; disagreements listed for adjudication)
  * Cohen's κ between A and B on the 40 shared rows (and human–AI agreement, reported separately)
  * precision of the keyword rule ("conservation" strata vs human Y), recall on the non-P strata
  * share of AI drafts kept vs changed; statement-quality distribution if 설명_품질 was filled
Video review 60 (MATTER_영상단위검수_60_AI초안.xlsx):
  * weighted estimates (stratum size / sample size) with stratified-bootstrap 95% CIs of: in-scope violation
    share in P, in-scope share hiding in P_out, HN contamination (in-scope violation among HN)
"""
import json
import numpy as np
import pandas as pd
from _common import parser, setup, wd

p = parser(__doc__)
p.add_argument("--check", default=None, help="llm_label_check_40.xlsx filled by a person (v3.14 default)")
p.add_argument("--check-csv", default=None, help="CSV saved by MATTER_라벨확인_40.html (no, 사람_보존위반, statement)")
p.add_argument("--prev-csv", default=None, help="v3.16: first checker's CSV; with --check-csv gives the two-person κ "
                                                 "on the shared statements")
p.add_argument("--sentences", default=None, help="optional: the 200-statement review sheet")
p.add_argument("--videos", default=None)
a, cfg = setup(p)


def kappa(x, y):
    x, y = np.asarray(x), np.asarray(y)
    cats = sorted(set(x) | set(y))
    po = np.mean(x == y)
    pe = sum(np.mean(x == c) * np.mean(y == c) for c in cats)
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


def wkappa(x, y, w):
    """Cohen's κ with sample weights (stratified sample -> population)."""
    x, y, w = np.asarray(x), np.asarray(y), np.asarray(w, float)
    w = w / w.sum()
    cats = sorted(set(x) | set(y))
    po = float(w[x == y].sum())
    pe = sum(float(w[x == c].sum()) * float(w[y == c].sum()) for c in cats)
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


def col(df, prefix):
    return next(c for c in df.columns if c.startswith(prefix))


res = {}
if a.check:
    Cs = pd.read_excel(a.check, sheet_name="확인").merge(pd.read_excel(a.check, sheet_name="answers"), on="no")
    h = Cs[col(Cs, "사람_보존위반")]
    ok = h.isin(["Y", "N"])
    hy = (h[ok] == "Y").to_numpy()
    ly = (Cs.loc[ok, "llm_conservation"] == "yes").to_numpy()
    ry = Cs.loc[ok, "rule_conservation"].astype(bool).to_numpy()
    tp = int((hy & ly).sum())
    res["llm_check"] = dict(n=int(ok.sum()), unsure=int((~ok).sum()), accuracy=float((hy == ly).mean()),
                            precision=tp / max(ly.sum(), 1), recall=tp / max(hy.sum(), 1),
                            kappa=kappa(hy, ly), rule_accuracy_same_items=float((hy == ry).mean()))
if a.check_csv:
    from _common import work_dir
    H = pd.read_csv(a.check_csv, encoding="utf-8-sig")
    H["statement"] = H.statement.str.strip()
    f_llm = work_dir(cfg) / "statements_llm.pkl"
    ref = pd.read_pickle(f_llm if f_llm.exists() else work_dir(cfg) / "statements.pkl")
    H = H.merge(ref.drop_duplicates("statement"), on="statement", how="left")
    ok = H["사람_보존위반"].isin(["Y", "N"])
    hy = (H.loc[ok, "사람_보존위반"] == "Y").to_numpy()
    out = dict(n=int(ok.sum()), unsure=int((~ok).sum()), human_Y_rate=float(hy.mean()) if ok.any() else None)
    if "conservation" in H:
        ry = H.loc[ok, "conservation"].fillna(False).astype(bool).to_numpy()
        out.update(rule_accuracy=float((hy == ry).mean()), rule_kappa=kappa(hy, ry))
    if "llm_conservation" in H:
        ly = (H.loc[ok, "llm_conservation"] == "yes").to_numpy()
        tp = int((hy & ly).sum())
        out.update(llm_accuracy=float((hy == ly).mean()), llm_precision=tp / max(ly.sum(), 1),
                   llm_recall=tp / max(hy.sum(), 1), llm_kappa=kappa(hy, ly))
        rng = np.random.default_rng(0)                      # v3.16: bootstrap 95% CIs over statements
        bs = rng.integers(0, len(hy), (2000, len(hy)))
        acc = [float((hy[b] == ly[b]).mean()) for b in bs]
        kap = [kappa(hy[b], ly[b]) for b in bs]
        out.update(llm_accuracy_ci=[float(np.quantile(acc, .025)), float(np.quantile(acc, .975))],
                   llm_kappa_ci=[float(np.nanquantile(kap, .025)), float(np.nanquantile(kap, .975))])
        # G7 (12/07 pre-registration §6, §7.9): the sheet over-samples LLM 'yes' (half / half), so the population
        # accuracy weights each LLM stratum by its share among all statements; κ with the same weights.
        ly_all = (ref["llm_conservation"] == "yes") if "llm_conservation" in ref else None
        if ly_all is not None and len(ly_all):
            wst = {True: float(ly_all.mean()) / max(ly.mean(), 1e-9), False: float(1 - ly_all.mean()) / max(1 - ly.mean(), 1e-9)}
            w = np.array([wst[bool(x)] for x in ly])
            out.update(llm_accuracy_weighted=float(np.average(hy == ly, weights=w)),
                       llm_kappa_weighted=wkappa(hy, ly, w), population_llm_yes_rate=float(ly_all.mean()))
        out["errors"] = dict(llm_yes_human_N=int((ly & ~hy).sum()),     # would put an HN-type video in P
                             llm_no_human_Y=int((~ly & hy).sum()),      # a real conservation violation left in HN
                             unsure=int((~ok).sum()))
    if a.prev_csv:                                          # v3.16: two checkers on the shared statements
        from matter.data.label_sheet import attach_statement
        P0 = attach_statement(pd.read_csv(a.prev_csv, encoding="utf-8-sig"), ref.statement)
        sh = H[["statement", "사람_보존위반"]].merge(P0[["statement", "사람_보존위반"]], on="statement", suffixes=("_b", "_a"))
        both = sh[sh["사람_보존위반_a"].isin(["Y", "N"]) & sh["사람_보존위반_b"].isin(["Y", "N"])]
        out["two_checkers"] = dict(shared=int(len(sh)), both_sure=int(len(both)),
                                   agreement=float((both["사람_보존위반_a"] == both["사람_보존위반_b"]).mean()) if len(both) else None,
                                   kappa=kappa(both["사람_보존위반_a"], both["사람_보존위반_b"]) if len(both) else None)
    res[f"check{len(H)}"] = out
if a.sentences is None:
    import json as _j
    _j.dump(res, open(wd(cfg, "results") / "review_stats.json", "w"), indent=2, ensure_ascii=False, default=float)
    print(_j.dumps(res, indent=2, ensure_ascii=False, default=float))
    raise SystemExit
S = pd.read_excel(a.sentences, sheet_name="검수")
cA, cB = col(S, "A_보존위반"), col(S, "B_보존위반")
S["human"] = np.where(S["검수자"] == "B", S[cB], S[cA])
shared = S[S["검수자"] == "A+B"].dropna(subset=[cA, cB])
if len(shared):
    res["kappa_A_B"] = kappa(shared[cA], shared[cB])
    res["shared_n"] = int(len(shared))
    S.loc[shared.index, "human"] = np.where(shared[cA] == shared[cB], shared[cA], "불일치")
    res["shared_disagreements"] = shared.loc[shared[cA] != shared[cB], "no"].tolist()
lab = S.dropna(subset=["human"])
lab = lab[lab["human"].isin(["Y", "N"])]
rule_pos = lab["층"].str.startswith("P_") | lab["층"].isin(["V6만"])
res["rule_precision"] = float((lab.loc[rule_pos, "human"] == "Y").mean()) if rule_pos.any() else None
res["missed_by_rule_rate_in_nonP"] = float((lab.loc[~rule_pos, "human"] == "Y").mean()) if (~rule_pos).any() else None
by_stratum = lab.groupby("층")["human"].apply(lambda s: float((s == "Y").mean())).to_dict()
res["human_Y_rate_by_stratum"] = by_stratum
ai = lab.dropna(subset=["AI_보존위반"])
ai = ai[ai["AI_보존위반"].isin(["Y", "N"])]
if len(ai):
    res["ai_kept_rate"] = float((ai["AI_보존위반"] == ai["human"]).mean())
    res["kappa_human_AI"] = kappa(ai["human"], ai["AI_보존위반"])
if "설명_품질" in S and S["설명_품질"].notna().any():
    res["statement_quality"] = S["설명_품질"].value_counts(normalize=True).round(3).to_dict()

if a.videos:
    Vd = pd.read_excel(a.videos, sheet_name="검수")
    yv, ys = col(Vd, "사람_보존위반"), col(Vd, "사람_범위안")
    Vd = Vd.dropna(subset=[yv])
    Vd["inscope_viol"] = (Vd[yv] == "Y") & (Vd[ys] == "Y")
    wcol = col(Vd, "표본가중치")
    rng = np.random.default_rng(0)

    def est(df):
        return float(np.average(df["inscope_viol"], weights=df[wcol])) if len(df) else np.nan

    for stratum, name in (("P", "P_inscope_share"), ("P_out", "P_out_inscope_share"), ("HN", "HN_contamination")):
        d = Vd[Vd["층"] == stratum]
        boots = [est(d.sample(len(d), replace=True, random_state=int(rng.integers(1e9)))) for _ in range(2000)] if len(d) else []
        res[name] = dict(n=int(len(d)), estimate=est(d),
                         ci=[float(np.nanquantile(boots, .025)), float(np.nanquantile(boots, .975))] if boots else None)
json.dump(res, open(wd(cfg, "results") / "review_stats.json", "w"), indent=2, ensure_ascii=False, default=float)
print(json.dumps(res, indent=2, ensure_ascii=False, default=float))
