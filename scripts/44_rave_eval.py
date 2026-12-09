"""Physion-Eval-RAVE evaluation (prereg §19): A. detection, B. time, B'. time given a flag, C. object, on the RAVE
subset (V1 = vanish, V2 = appear).

  python scripts/44_rave_eval.py $S --split val                         # + m0_sw_val.csv from 45 if present
  python scripts/44_rave_eval.py $S --sheet --n 50                      # the label-check list (no scores in it)
  python scripts/44_rave_eval.py $S --precision --human <checker CSV>   # RAVE label precision on the audited 200
  python scripts/44_rave_eval.py $S --split test                        # once, after the freezes and the val run

RAVE = processed P videos whose LLM labels say rigid and V1 / V2; negatives CN / HN as in E1–E3 (other P are left out).
Final rule: R-exist on v1b (adopted regardless of its score, prereg §19), unless --final-rule is given.
Ground truth: every time and interval in the LLM 'yes' / rigid / V1-V2 expert sentences of the video
(work/statements_llm.pkl; without it, 17's gt_events_<split>.csv). Hit = within tol of any of them.
A. AUROC (E1' vs CN, E2' vs HN, E3' vs HN+CN) with source-scene bootstrap CIs (M0 / M4 / M4-late from the final rule's
   run, so M4 uses the same existence check); detection rate of M0 / M4 at the rule's
   false-alarm rate, with thresholds set on val negatives and reused unchanged on test.
B. One time per RAVE video: the rule's top trusted V1/V2 event (largest Z); M0 sliding window (45; length and rule
   chosen on val -> results/m0_sw_rule.json); the earliest unverified track end / start (no MATTER checks); a
   constant (median expert time of train RAVE videos); chance (each method's times shuffled). A video without a
   prediction is a miss. Median error is compared on the videos both methods predicted.
B'. Hit rate among the videos each method flags (rule verdict; M0 above its val threshold), and paired on the videos
   both flag. Reported next to B, never instead of it.
C. Rule: hit with the right type (V1 / V2) and with the right object (exact, normalised; synonym table supplementary).
Also: the share of RAVE sentences whose object is among the caption nouns MATTER tracks (an upper bound)."""
from __future__ import annotations
import copy
import json
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from _common import parser, setup, videos, load_all_series, EVAL_SUBSETS, ROOT
from matter.eval.metrics import auroc, unknown_as_zero, scene_bootstrap
from matter.eval import rave as RV

NEG = {"E1' vs CN": ("CN",), "E2' vs HN": ("HN",), "E3' vs HN+CN": ("HN", "CN")}
FUSION = ["M0", "M4", "M4-late"]
TOLS = (0.5, 1.0)
SW_CHOICES = [(1.0, "max"), (1.0, "jump"), (2.0, "max"), (2.0, "jump")]


def final_rule(v1: Path, v1b: Path, forced: str | None):
    """(rule name, its work dir, label). Default R-exist on v1b (prereg §19); --final-rule NAME@v1|v1b overrides."""
    name, which = "R-exist", "v1b"
    if forced:
        name, _, which = forced.partition("@")
        which = which or ("v1b" if name == "R-exist" else "v1")
    if which not in ("v1", "v1b"):
        raise SystemExit(f"--final-rule {forced}: use NAME@v1 or NAME@v1b")
    return name, (v1b if which == "v1b" else v1), f"{name} ({which})"


def load_statements(cfg):
    from _common import work_dir
    f = work_dir(cfg) / "statements_llm.pkl"
    return pd.read_pickle(f) if f.exists() else None


def ground_truth(cfg, R: Path, split: str, ids, S):
    if S is not None:
        return RV.gt_from_statements(S, ids), "statements_llm.pkl (all times and intervals)"
    gf = R / f"gt_events_{split}.csv"
    if not gf.exists():
        raise SystemExit(f"no work/statements_llm.pkl and no {gf} (python scripts/17_build_gt_events.py $S --split {split})")
    return RV.gt_from_events_csv(pd.read_csv(gf), ids), f"{gf.name} (first time of each sentence)"


def sheet(cfg, v1: Path, n: int, seed: int = 1209):
    """The label-check list (prereg §19): val + test RAVE videos in a fixed random order; no scores in it."""
    V = videos(cfg)
    V = V[V.subset.isin(EVAL_SUBSETS) & V.split.isin(["val", "test"])].reset_index(drop=True)
    R = V[RV.rave_mask(V)].sample(frac=1.0, random_state=seed).head(n)
    out = v1 / "results" / f"rave_check{n}.csv"
    R.assign(order=range(1, len(R) + 1), video_file=R.filename.astype(str).map(lambda f: f if f.endswith(".mp4") else f + ".mp4"),
             judgement="", object="", kind="", time_s="", note="")[
        ["order", "video_id", "video_file", "split", "judgement", "object", "kind", "time_s", "note"]].to_csv(out, index=False)
    print(f"{len(R)} videos -> {out} (judge in this order, Y / N / ?; no scores shown)")


def precision(cfg, v1: Path, human: str, key: str | None):
    """Of the audited sentences whose video is in RAVE, how many the checker confirmed (Y) with pattern V1 / V2."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("hs", ROOT / "scripts" / "33_human_subset.py")
    hs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hs)
    H = pd.read_csv(human, encoding="utf-8-sig")
    K = pd.read_csv(key or v1 / "results" / "label_check_200_key.csv")
    J = hs.join(H, K)
    V = videos(cfg).set_index("video_id")
    J = J[J.video_id.isin(V.index)]
    rv = RV.rave_mask(V.reset_index())
    J["rave"] = J.video_id.isin(set(V.index[rv]))
    J["split"] = J.video_id.map(V["split"])
    pat = J.human_pattern.fillna("").astype(str)
    J["Y"] = J.human.astype(str).str.upper().eq("Y")
    J["Y_V1V2"] = J.Y & pat.str.contains("V1|V2")
    rows = []
    for name, g in (("all", J), *((f"split {s}", g) for s, g in J.groupby("split"))):
        g = g[g.rave]
        rows.append(dict(group=name, rave_sentences=len(g), rave_videos=g.video_id.nunique(), human_Y=int(g.Y.sum()),
                         human_Y_V1V2=int(g.Y_V1V2.sum()), precision_Y=g.Y.mean() if len(g) else np.nan,
                         precision_Y_V1V2=g.Y_V1V2.mean() if len(g) else np.nan))
    P = pd.DataFrame(rows)
    P.to_csv(v1 / "results" / "rave_label_precision.csv", index=False)
    print("RAVE label precision on the audited sentences (the checker's labels; LLM pattern agreement in 15):")
    print(P.round(3).to_string(index=False))


def caption_ceiling(V: pd.DataFrame, S, ids) -> pd.DataFrame:
    """Share of RAVE V1 / V2 sentences whose object noun is among the caption nouns MATTER prompts SAM with."""
    from matter.perception.prompts import caption_nouns
    if S is None or "caption" not in V:
        return pd.DataFrame()
    cap = V.set_index("video_id").caption
    S = S[S.video_id.isin(set(ids)) & (S.llm_conservation == "yes") & (S.llm_material == "rigid")]
    rows = []
    for r in S.itertuples():
        pats = [p for p in RV.pattern_list(r.llm_patterns) if p in RV.EXIST]
        if not pats:
            continue
        nouns = RV.statement_nouns(r.statement, getattr(r, "llm_object", None))
        tracked = {RV.norm_noun(n) for n in caption_nouns(str(cap.get(r.video_id, "")), 99)}
        kind = "+".join(sorted(pats))
        rows.append(dict(pattern=kind, status="no lexicon noun in the sentence" if not nouns else
                         ("object in caption" if nouns & tracked else "object not in caption")))
    if not rows:
        return pd.DataFrame()
    C = pd.DataFrame(rows).groupby(["pattern", "status"]).size().rename("sentences").reset_index()
    C["share"] = C.sentences / C.groupby("pattern").sentences.transform("sum")
    return C


def main():
    p = parser(__doc__)
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--v1", default="work")
    p.add_argument("--v1b", default="work_v1b")
    p.add_argument("--fusion-tag", default="cf")
    p.add_argument("--final-rule", default=None, help="e.g. R-exist@v1b (default) or R-full@v1")
    p.add_argument("--sheet", action="store_true")
    p.add_argument("--n", type=int, default=50, help="--sheet: list length")
    p.add_argument("--precision", action="store_true")
    p.add_argument("--human", default=None)
    p.add_argument("--key", default=None)
    p.add_argument("--n-perm", type=int, default=1000)
    p.add_argument("--tag", default="", help="suffix for every output file, e.g. v2geo (prereg §20); empty = v1b files")
    a, cfg = setup(p)
    v1, v1b = Path(a.v1), Path(a.v1b)
    if a.sheet:
        return sheet(cfg, v1, a.n)
    if a.precision:
        if not a.human:
            raise SystemExit("--precision needs --human <checker CSV>")
        return precision(cfg, v1, a.human, a.key)
    n_boot = int(cfg.get("eval", {}).get("bootstrap", 2000))
    rname, rwork, rlabel = final_rule(v1, v1b, a.final_rule)
    R = v1 / "results"
    tg = f"_{a.tag}" if a.tag else ""
    thr_f = R / f"rave_thresholds{tg}.json"
    if a.split == "test":
        if not (any(R.glob("frozen_*")) and any((rwork / "results").glob("frozen_*"))):
            raise SystemExit("test is read after the freezes only (prereg §19)")
        if not thr_f.exists():
            raise SystemExit("run --split val first: test reuses the val thresholds (prereg §19 A)")

    # ------------------------------------------------------------- the videos (same set for every method)
    Vall = videos(cfg)
    V = Vall[Vall.subset.isin(EVAL_SUBSETS) & (Vall.split == a.split)].reset_index(drop=True)
    ft = f"_{a.fusion_tag}" if a.fusion_tag else ""
    FR = rwork / "results"                       # M0 / M4 from the same run as the final rule (M4 on its features)
    ff = FR / f"fusion_scores_e3{ft}.pkl"
    fus = pd.read_pickle(ff if ff.exists() else FR / "fusion_scores_e3.pkl")
    print(f"learned scores: {ff if ff.exists() else FR / 'fusion_scores_e3.pkl'}")
    fus = fus[fus.split == a.split]
    raw = {}
    for m in FUSION:
        g = fus[fus.model == m]
        if len(g):
            raw[m] = [gs.set_index("video_id").score.reindex(V.video_id).to_numpy(float) for _, gs in g.groupby("seed")]
    for work, picks in ((v1, {"R-pvb": "R-pvb", "R-full": "R-full (v1)"}),
                        (v1b, {"R-full": "R-full (v1b)", "R-exist": "R-exist (v1b)"})):
        f = work / "results" / "rule_scores.pkl"
        if f.exists():
            Sc = pd.read_pickle(f)
            for m, lab in picks.items():
                g = Sc[Sc.model == m].set_index("video_id")
                if len(g):
                    raw[lab] = g.score.reindex(V.video_id).to_numpy(float)
    if "M0" not in raw or rlabel not in raw:
        raise SystemExit(f"missing M0 or {rlabel} scores")
    keep = np.ones(len(V), bool)
    for m in FUSION:
        for s in raw.get(m, []):
            keep &= np.isfinite(s)
    keep &= V.video_id.isin(set(pd.read_pickle(rwork / "results" / "rule_scores.pkl").video_id)).to_numpy()
    V = V[keep].reset_index(drop=True)
    raw = {k: ([s[keep] for s in v] if isinstance(v, list) else v[keep]) for k, v in raw.items()}
    sub, scenes = V.subset.to_numpy(), V.scene.astype(str).to_numpy()
    rave = RV.rave_mask(V)
    ev = pickle.load(open(rwork / "results" / "rule_events.pkl", "rb"))
    tau = ev["chosen"][rname]["tau_c"]
    events = ev["events"][rname]
    S = load_statements(cfg)
    gts, gt_src = ground_truth(cfg, R, a.split, V.video_id[rave], S)
    rows_c = []
    for sp, g in V[rave].groupby("split"):
        rows_c.append(dict(split=sp, videos=len(g), scenes=g.scene.nunique(), with_time=int(g.video_id.isin(set(gts)).sum()),
                           **({f"model: {k}": int(n) for k, n in g.model.value_counts().items()} if "model" in g else {})))
    Cn = pd.DataFrame(rows_c)
    Cn.to_csv(R / f"rave_counts_{a.split}{tg}.csv", index=False)
    print(f"{a.split}: {len(V)} videos with every score; RAVE {int(rave.sum())} in {len(set(scenes[rave]))} scenes, "
          f"{len(gts)} with an expert time [{gt_src}]; final rule {rlabel} (tau_C {tau})")
    print(Cn.to_string(index=False))

    # ------------------------------------------------------------- A. detection
    saved = json.load(open(thr_f)) if a.split == "test" else {}
    new_thr, rows = {}, []
    for task, negs in NEG.items():
        sel = rave | np.isin(sub, negs)
        y = rave[sel].astype(int)
        if y.sum() == 0 or y.sum() == len(y):
            continue
        Ssel = {k: ([x[sel] for x in v] if isinstance(v, list) else unknown_as_zero(v[sel])) for k, v in raw.items()}
        res, diffs = scene_bootstrap(auroc, y, Ssel, scenes[sel], n_boot=n_boot)
        for k in Ssel:
            row = dict(view="AUROC", task=task, model=k, n_pos=int(y.sum()), n_neg=int(len(y) - y.sum()),
                       value=res[k]["est"], lo=res[k]["lo"], hi=res[k]["hi"])
            d, sgn = diffs.get(("M0", k)), -1
            if d is None:
                d, sgn = diffs.get((k, "M0")), 1
            if d is not None and k != "M0":
                row.update(minus_M0=sgn * d["est"], d_lo=d["lo"] if sgn == 1 else -d["hi"],
                           d_hi=d["hi"] if sgn == 1 else -d["lo"])
            rows.append(row)
        verdict = np.array([RV.has_violation(events.get(v, []), tau, rname == "R-exist") for v in V.video_id[sel]])
        md, thr = RV.matched_detection(verdict, {k: [x[sel] for x in raw[k]] for k in FUSION if k in raw}, y,
                                       scenes[sel], thresholds=saved.get(task), n_boot=n_boot)
        new_thr[task] = thr
        for r in md:
            rows.append(dict(view="recall at the rule's val FPR" if a.split == "test" else "recall at the rule's FPR",
                             task=task, model=rlabel if r["model"] == "rule" else r["model"],
                             n_pos=int(y.sum()), n_neg=int(len(y) - y.sum()), value=r["recall"], fpr=r["fpr"],
                             minus_rule=r.get("minus_rule"), d_lo=r.get("lo"), d_hi=r.get("hi")))
    A = pd.DataFrame(rows)
    A.to_csv(R / f"rave_detection_{a.split}{tg}.csv", index=False)

    # ------------------------------------------------------------- B. one time per video
    vid_idx = {v: i for i, v in enumerate(V.video_id)}
    tv = [v for v in V.video_id[rave] if v in gts]
    sc_t = np.array([scenes[vid_idx[v]] for v in tv])
    G = [gts[v] for v in tv]
    top = [RV.top_event(events.get(v, []), tau) for v in tv]
    preds = {rlabel: np.array([e.t if e is not None else np.nan for e in top])}
    c2 = copy.deepcopy(cfg)
    c2["paths"]["work"] = str(rwork)
    series = load_all_series(c2, tv)
    preds["unverified track end/start"] = np.array([RV.unverified_track_time(series[v]["objs"]) if v in series else np.nan
                                                    for v in tv])
    tr = Vall[Vall.subset.isin(EVAL_SUBSETS) & (Vall.split == "train")].reset_index(drop=True)
    tr_ids = tr.video_id[RV.rave_mask(tr)]
    gtr = RV.gt_from_statements(S, tr_ids) if S is not None else {}
    if not gtr and (R / "gt_events_train.csv").exists():
        gtr = RV.gt_from_events_csv(pd.read_csv(R / "gt_events_train.csv"), tr_ids)
    if gtr:
        c_med = float(np.median([np.mean([(x[0] + x[1]) / 2 for x in g]) for g in gtr.values()]))
        preds[f"constant ({c_med:.2f}s, train median)"] = np.full(len(tv), c_med)
    else:
        c_med = np.nan
    sw_note = "M0 sliding window: m0_sw file not found (run 45_m0_sliding.py)"
    swf, rule_f = R / f"m0_sw_{a.split}.csv", R / "m0_sw_rule.json"
    if swf.exists():
        SW = pd.read_csv(swf)

        def sw_preds(L, rule):
            g = SW[np.isclose(SW.length, L)]
            return np.array([RV.sw_predict(h.t0, h.t1, h.logit, rule) if len(h) else np.nan
                             for h in (g[g.video_id == v] for v in tv)])
        if a.split == "val":
            cand = {(L, rule): RV.time_hits(sw_preds(L, rule), G, 0.5).mean() for L, rule in SW_CHOICES
                    if np.isclose(SW.length, L).any()}
            if cand:
                best = max(cand, key=lambda k: (cand[k], -SW_CHOICES.index(k)))
                json.dump(dict(length=best[0], rule=best[1], val_hit05=cand[best],
                               all={f"{L}s/{r}": h for (L, r), h in cand.items()}), open(rule_f, "w"), indent=2)
                preds[f"M0-sw ({best[0]:g}s, {best[1]})"] = sw_preds(*best)
                sw_note = "M0 sliding window, val choice (hit ±0.5 s): " + ", ".join(
                    f"{L:g}s/{r} {h:.3f}" for (L, r), h in cand.items()) + f" -> {best[0]:g}s/{best[1]}"
        else:
            ch = json.load(open(rule_f))
            preds[f"M0-sw ({ch['length']:g}s, {ch['rule']})"] = sw_preds(ch["length"], ch["rule"])
            sw_note = f"M0 sliding window, fixed on val: {ch['length']:g}s/{ch['rule']}"

    # which RAVE videos each method flags (B'): the rule by its verdict; M0 and M0-sw by the seed-mean M0 score above
    # the threshold giving the rule's false-alarm rate on the E3' negatives (set on val, reused on test)
    negs = np.isin(sub, ("HN", "CN"))
    m0 = np.mean(raw["M0"], axis=0)
    verd_all = np.array([RV.has_violation(events.get(v, []), tau, rname == "R-exist") for v in V.video_id])
    if a.split == "test":
        thr_m0 = saved["M0 seed-mean (flag)"]
    else:
        thr_m0 = RV.threshold_at(m0[negs], float(verd_all[negs].mean()) if negs.any() else np.nan)
    new_thr["M0 seed-mean (flag)"] = thr_m0
    fpr_flag = float(verd_all[negs].mean()) if negs.any() else np.nan       # the rule's false-alarm rate on this split
    flagged = {rlabel: np.array([verd_all[vid_idx[v]] for v in tv], bool)}
    for k in preds:
        if k.startswith("M0-sw"):
            flagged[k] = np.array([m0[vid_idx[v]] > thr_m0 for v in tv], bool)
    if a.split == "val":
        json.dump(new_thr, open(thr_f, "w"), indent=2, default=float)

    trow, hits = [], {}
    for k, p_ in preds.items():
        for tol in TOLS:
            h = RV.time_hits(p_, G, tol)
            hits[(k, tol)] = h
            cm, clo, chi = RV.chance_hits(p_, G, tol, a.n_perm) if not k.startswith("constant") else (np.nan,) * 3
            trow.append(dict(method=k, tol=tol, n=len(tv), predicted=int(np.isfinite(p_).sum()), hit=float(h.mean()) if len(h) else np.nan,
                             chance=cm, chance_lo=clo, chance_hi=chi))
    syn = RV.load_synonyms(ROOT / "configs" / "rave_synonyms.yaml")
    for tol in TOLS:                                                     # C. type and object (rule only)
        m = [RV.matched_gt(p_, g, tol) for p_, g in zip(preds[rlabel], G)]
        typ = [float(x is not None and e is not None and e.pattern in x[2]) for x, e in zip(m, top)]
        obj = [float(x is not None and e is not None and RV.object_match(e.obj, x[3])) for x, e in zip(m, top)]
        osy = [float(x is not None and e is not None and RV.object_match(e.obj, x[3], syn)) for x, e in zip(m, top)]
        for lab, v in (("+type", typ), ("+object (exact)", obj), ("+object (synonyms)", osy)):
            trow.append(dict(method=f"{rlabel} {lab}", tol=tol, n=len(tv), hit=float(np.mean(v)) if v else np.nan))
    T = pd.DataFrame(trow)
    T.to_csv(R / f"rave_time_{a.split}{tg}.csv", index=False)

    drow, crow = [], []
    err = {k: RV.abs_err(p_, G) for k, p_ in preds.items()}
    for k in preds:
        if k == rlabel or not len(tv):
            continue
        both_pred = np.isfinite(preds[rlabel]) & np.isfinite(preds[k])
        for tol in TOLS:
            est, lo, hi = RV.scene_boot_mean_diff(hits[(rlabel, tol)], hits[(k, tol)], sc_t, n_boot)
            drow.append(dict(a=rlabel, b=k, tol=tol, on="all RAVE videos", n=len(tv), diff=est, lo=lo, hi=hi,
                             reading="rule better" if lo > 0 else ("baseline better" if hi < 0 else "not shown"),
                             both_predicted=int(both_pred.sum()),
                             median_err_a=float(np.median(err[rlabel][both_pred])) if both_pred.any() else np.nan,
                             median_err_b=float(np.median(err[k][both_pred])) if both_pred.any() else np.nan))
    for k, f in flagged.items():                                         # B'. conditional on a flag
        for tol in TOLS:
            h = hits[(k, tol)]
            crow.append(dict(method=k, tol=tol, flagged=int(f.sum()), of=len(tv), fpr_matched=fpr_flag,
                             hit_given_flagged=float(h[f].mean()) if f.any() else np.nan))
        if k != rlabel:
            both = flagged[rlabel] & f
            for tol in TOLS:
                est, lo, hi = (RV.scene_boot_mean_diff(hits[(rlabel, tol)][both], hits[(k, tol)][both], sc_t[both], n_boot)
                               if both.sum() >= 2 else (np.nan,) * 3)
                drow.append(dict(a=rlabel, b=k, tol=tol, on="videos both flag", n=int(both.sum()), diff=est, lo=lo, hi=hi,
                                 reading="rule better" if lo > 0 else ("baseline better" if hi < 0 else "not shown")))
    CND, D = pd.DataFrame(crow), pd.DataFrame(drow)
    CND.to_csv(R / f"rave_time_conditional_{a.split}{tg}.csv", index=False)
    D.to_csv(R / f"rave_time_diff_{a.split}{tg}.csv", index=False)
    CC = caption_ceiling(V, S, V.video_id[rave])
    if len(CC):
        CC.to_csv(R / f"rave_caption_ceiling_{a.split}{tg}.csv", index=False)
    pd.DataFrame(dict(video_id=tv, scene=sc_t,
                      gt=[";".join(f"{x[0]:g}" if x[0] == x[1] else f"{x[0]:g}-{x[1]:g}" for x in g) for g in G],
                      **{f"pred: {k}": p_ for k, p_ in preds.items()},
                      **{f"flag: {k}": f for k, f in flagged.items()},
                      rule_pattern=[e.pattern if e else "" for e in top],
                      rule_object=[e.obj.split("#")[0] if e else "" for e in top])).to_csv(
        R / f"rave_time_videos_{a.split}{tg}.csv", index=False)

    pd.set_option("display.width", 220)
    print("\nA. detection")
    print(A.round(3).to_string(index=False))
    print(f"\nB/C. time ({len(tv)} RAVE videos with an expert time)\n{sw_note}")
    print(T.round(3).to_string(index=False))
    if len(CND):
        print("\nB'. conditional on a flag:")
        print(CND.round(3).to_string(index=False))
    if len(D):
        print("\nrule - baseline hit rate (source-scene bootstrap; median errors on the videos both predicted):")
        print(D.round(3).to_string(index=False))
    if len(CC):
        print("\nRAVE sentences whose object is a caption noun MATTER tracks (upper bound on what it can see):")
        print(CC.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
