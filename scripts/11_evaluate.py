"""Test-set evaluation, run once after every setting is frozen on train/val (plan §5.2).

Video level, for E1 (P vs CN), E2 (P vs HN), E3 (P vs HN+CN, main) with the e3 models and E4 ((P+HN) vs CN)
with the e4 models: AUROC (primary), AP, operating point at τ_video fixed on CN-val (TPR(P), FPR(CN), FPR(HN),
FPR(neg), balanced accuracy), TPR@FPR<=10% on the test ROC, positives / negatives and positive rate.
Evaluation sets (plan §5.2 table): learned models on the whole test set; rule engines on (1) the whole test set
with Unknown = 0 ("no evidence") and (2) the common evaluable subset of all rule engines.
Uncertainty: source-scene bootstrap 95% CIs; paired differences read as supports / not shown / degradation;
learned models: per-seed metric, then mean ± sd over seeds.
Coverage: video / object / time coverage overall and for P, HN, CN separately; exempt (out of scope) vs checked.
Coverage–performance curve over τ_C for R-full. Shortcut check: logistic regression on duration and FPS.
Recall per material and per pattern (auxiliary; LLM labels when present). Pour relations: 'sink only' vs
'source+sink' checkable. HN-reweighted E3/E4 (supplementary): HN test videos weighted by (HN + HN_rest) / HN in the
test split, i.e. the original HN:CN ratio before the data.subset_max cap.
E5 (optional): --gt-events CSV (video_id, t, pattern, obj_cat[, complete]) from 17_build_gt_events.py
-> time / time+pattern / time+object-category levels, on recorded events and on the complete-annotation subset.
"""
import json
import pickle
import numpy as np
import pandas as pd
from _common import parser, setup, videos, wd, load_all_series, EVAL_SUBSETS
from matter.engine.core import video_score, trusted
from matter.eval.metrics import (auroc, ap, operating_point, tpr_at_fpr_curve, unknown_as_zero, threshold_at_fpr,
                                 scene_bootstrap, match_events)

p = parser(__doc__)
p.add_argument("--gt-events", default=None)
p.add_argument("--require-e5", action="store_true", help="fail if E5 cannot be computed (Monday chain)")
p.add_argument("--no-bootstrap", action="store_true")
p.add_argument("--fusion-tag", default="", help="'cf': fusion scores trained on cross-fitted VideoMAE features")
a, cfg = setup(p)
R = wd(cfg, "results")
V_all = videos(cfg)
V = V_all[V_all.subset.isin(EVAL_SUBSETS)]
# HN reweighting (supplementary): the HN cap keeps ~600 of ~5,400; weight test HN back to the original count
_te = V_all[V_all.split == "test"].subset
W_HN = float(((_te == "HN") | (_te == "HN_rest")).sum() / max((_te == "HN").sum(), 1))
meta = V.set_index("video_id")
rules = pd.read_pickle(R / "rule_scores.pkl")
settings = pickle.load(open(R / "rule_events.pkl", "rb"))
FT = f"_{a.fusion_tag}" if a.fusion_tag else ""
fus = {t: pd.read_pickle(R / f"fusion_scores_{t}{FT}.pkl") for t in ("e3", "e4") if (R / f"fusion_scores_{t}{FT}.pkl").exists()}
test_all = V[V.split == "test"].video_id.tolist()
cnval = V[(V.split == "val") & (V.subset == "CN")].video_id.tolist()
NB = 0 if a.no_bootstrap else cfg["eval"]["bootstrap"]
TASKS = {"E1": (["P"], ["CN"]), "E2": (["P"], ["HN"]), "E3": (["P"], ["HN", "CN"]), "E4": (["P", "HN"], ["CN"])}
RULES = [m for m in rules.model.unique()]
LADDER = ["R-agn", "R-mat-obs", "R-mat", "R-full"]


def task_ids(task, ids):
    pos, neg = TASKS[task]
    ids = [v for v in ids if meta.loc[v, "subset"] in pos + neg]
    y = np.array([1 if meta.loc[v, "subset"] in pos else 0 for v in ids])
    return ids, y


def rule_scores(model, ids):
    g = rules[rules.model == model].set_index("video_id")
    return g.reindex(ids).score.to_numpy(float)


def fusion_scores(task_model, model, ids, split="test"):
    g = fus[task_model]
    out = []
    for seed, gs in g[(g.model == model) & (g.split == split)].groupby("seed"):
        out.append(gs.set_index("video_id").reindex(ids).score.to_numpy(float))
    return out


def metrics(y, s, sub, thr):
    out = dict(AUROC=auroc(y, s), AP=ap(y, s), TPR_at_FPR10=tpr_at_fpr_curve(y, s),
               **{k: v for k, v in operating_point(y, s, sub, thr).items() if k != "threshold"})
    if (sub == "HN").any() and W_HN != 1.0:            # supplementary: original HN:CN ratio
        from sklearn.metrics import roc_auc_score, average_precision_score
        w = np.where(sub == "HN", W_HN, 1.0)
        s_ = np.asarray(s, float)
        ok = np.isfinite(s_)
        if len(np.unique(y[ok])) == 2:
            out["AUROC_wHN"] = float(roc_auc_score(y[ok], s_[ok], sample_weight=w[ok]))
            out["AP_wHN"] = float(average_precision_score(y[ok], s_[ok], sample_weight=w[ok]))
    return out


report, paired, ci_tab = {}, {}, {}
common = [v for v in test_all if all(np.isfinite(rule_scores(m, [v]))[0] for m in RULES if m in LADDER + ["R-pvb", "R-pvb-cal"])]
for task in TASKS:
    for setname, base_ids in (("full", test_all), ("common_evaluable", common)):
        ids, y = task_ids(task, base_ids)
        if len(np.unique(y)) < 2:
            continue
        sub = meta.loc[ids, "subset"].to_numpy()
        scenes = meta.loc[ids, "scene"].to_numpy()
        key = f"{task}/{setname}"
        rep, scores = {}, {}
        header = dict(n_pos=int(y.sum()), n_neg=int((1 - y).sum()), pos_rate=float(y.mean()),
                      **{f"n_{s}": int((sub == s).sum()) for s in ("P", "HN", "CN")})
        if task != "E4":
            for m in RULES:
                s_raw = rule_scores(m, ids)
                s = unknown_as_zero(s_raw)
                thr = settings["chosen"].get(m, {}).get("tau_video", np.inf)
                rep[m] = dict(**metrics(y, s, sub, thr), unknown_rate=float(np.mean(~np.isfinite(s_raw))))
                scores[m] = s
        tm = "e4" if task == "E4" else "e3"
        if setname == "full" and tm in fus:
            for m in fus[tm].model.unique():
                per = fusion_scores(tm, m, ids)
                vals = fusion_scores(tm, m, cnval, "val")
                ops = [metrics(y, t, sub, threshold_at_fpr(v, cfg["engine"]["target_fpr_cn"])) for t, v in zip(per, vals)]
                rep[m] = {k: float(np.nanmean([o[k] for o in ops])) for k in ops[0]}
                rep[m]["AUROC_seed_sd"] = float(np.std([o["AUROC"] for o in ops]))
                scores[m] = per
        if NB and scores:
            res, diffs = scene_bootstrap(auroc, y, scores, scenes, n_boot=NB)
            for m in res:
                rep[m]["AUROC_CI"] = [res[m]["lo"], res[m]["hi"]]
            keep = {("R-full", "R-agn"), ("R-full", "R-pvb"), ("R-full", "R-pvb-cal"), ("R-full", "R-mat"),
                    ("R-mat-obs", "R-agn"), ("R-mat", "R-mat-obs"), ("R-pvb-cal", "R-pvb"),
                    ("M4", "M0"), ("M4", "M0+Raw-q+"), ("M4", "M0+Raw-q"), ("M4", "M0+Cap"), ("M4", "M0+Qual"),
                    ("M4", "M3"), ("M4", "M4-mat"), ("M4", "M4-I"), ("M4", "M4-V6"), ("M4", "M4-Unknown"),
                    ("M4", "M4-cam"), ("M4", "M4-focal"), ("R-full", "M0"), ("R-full", "M4"),
                    ("M4", "M0+Liq"), ("M4", "M0+Mat4"), ("R-full-cnhn", "R-full"),
                    ("M4-late", "M0"), ("M4-late", "M4"), ("M4-late", "M0+Raw-q+"), ("M4-late", "M0+Liq"),
                    ("M4-late", "M4-late-mat"), ("M4-late", "M4-late-I"), ("M4-late", "M4-late-V6"),
                    ("M4-late", "M4-late-Unknown")}
            for (x, z), d in diffs.items():
                if (x, z) in keep or (z, x) in keep:
                    if (z, x) in keep:
                        d = dict(est=-d["est"], lo=-d["hi"], hi=-d["lo"],
                                 reading={"supports": "degradation", "degradation": "supports"}.get(d["reading"], d["reading"]))
                        x, z = z, x
                    paired[f"{key}: {x} - {z}"] = d
        report[key] = dict(set=header, models=rep)

# ---------------- coverage (three units, by subset; exempt vs checked)
cov_rows = []
test_rules = rules[rules.video_id.isin(test_all)]
for m, g in test_rules.groupby("model"):
    if "n_windows" not in g or g.n_windows.isna().all():
        continue
    for sub, gg in [("all", g)] + list(g.groupby("subset")):
        cov_rows.append(dict(model=m, subset=sub, video_cov=float(np.isfinite(gg.score).mean()),
                             object_cov=float(gg.n_obj_trusted.sum() / max(gg.n_obj.sum(), 1)),
                             time_cov=float(gg.n_trusted.sum() / max(gg.n_windows.sum(), 1)),
                             exempt_objects=int(gg.get("exempt", pd.Series(0)).sum()),
                             checked_normal_videos=int((gg.score == 0).sum())))
coverage = pd.DataFrame(cov_rows)

# ---------------- coverage–performance curve over τ_C (R-full)
curve = []
ev, cc = settings["events"].get("R-full", {}), settings["check_conf"].get("R-full", {})
ids3, y3 = task_ids("E3", test_all)
for tc in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
    sc = np.array([video_score(ev.get(v, []), cc.get(v, []), tc)[0] for v in ids3])
    ok = np.isfinite(sc)
    curve.append(dict(tau_c=tc, video_cov=float(ok.mean()), AUROC_full=auroc(y3, unknown_as_zero(sc)),
                      AUROC_evaluable=auroc(y3[ok], sc[ok]) if ok.sum() > 10 and len(np.unique(y3[ok])) == 2 else np.nan))

# ---------------- shortcut check: duration + FPS only
data = load_all_series(cfg, V.video_id)
FPS = {"Sora 2": 30, "Veo 3.1 Fast": 24, "Kling 2.5": 24, "Hailuo 2.3": 24, "Wan 2.2": 24}
def xy(split):
    d = V[(V.split == split) & V.video_id.isin(data)]
    X = np.c_[[data[v]["duration"] for v in d.video_id], [FPS.get(m, 24) for m in d.model]]
    return X, (d.subset == "P").to_numpy(int), d
from sklearn.linear_model import LogisticRegression  # noqa: E402
Xtr, ytr, _ = xy("train")
Xte, yte, dte = xy("test")
shortcut = None
if len(np.unique(ytr)) == 2 and len(np.unique(yte)) == 2:
    lr = LogisticRegression().fit(Xtr, ytr)
    shortcut = dict(E3_AUROC=auroc(yte, lr.predict_proba(Xte)[:, 1]))

# ---------------- recall per material / pattern (P test videos, R-full at τ_video)
thr = settings["chosen"]["R-full"]["tau_video"]
rf = rules[(rules.model == "R-full")].set_index("video_id")
Ptest = V[(V.split == "test") & (V.subset == "P")]
rec = []
for name in ("material", "pattern"):
    col = f"{name}s_llm" if f"{name}s_llm" in Ptest else f"{name}s_rule"   # final labels are the LLM ones when run
    if col not in Ptest:
        continue
    vals = sorted({x for s in Ptest[col].fillna("") for x in s.split("|") if x})
    for val in vals:
        ids = Ptest[Ptest[col].fillna("").str.split("|").map(lambda l: val in l)].video_id
        s = unknown_as_zero(rf.reindex(ids).score.to_numpy(float))
        rec.append(dict(by=name, value=val, n=len(ids), recall=float((s >= thr).mean()) if len(ids) else np.nan))

# ---------------- pour relations: sink only vs source+sink
pours = pd.DataFrame([dict(video_id=v, subset=meta.loc[v, "subset"], **r) for v in test_all if v in data
                      for r in data[v].get("relations", []) if r["kind"] == "pour"])
pour_tab = pours.groupby(["checkable", "subset"]).size().unstack(fill_value=0).to_dict() if len(pours) else {}

out = dict(video=report, paired=paired, coverage=coverage.to_dict("records"), coverage_curve=curve,
           shortcut=shortcut, recall=rec, pour_checkable=pour_tab, rule_settings=settings["chosen"], W_HN=W_HN)
if "E1/full" in report and "E2/full" in report and "M0" in report["E1/full"]["models"]:
    out["H1_M0_E1_minus_E2"] = report["E1/full"]["models"]["M0"]["AUROC"] - report["E2/full"]["models"]["M0"]["AUROC"]

SCOPE = ("V1", "V2", "V3", "V4")                      # 12/08 pre-registration §10.1–10.2: main E5 scope
if a.require_e5 and not a.gt_events:
    raise SystemExit("E5 FAILED: --gt-events is required (pre-registration §10.2); run 17_build_gt_events.py")
if a.gt_events:
    gt = pd.read_csv(a.gt_events)
    if gt.empty or gt.t.notna().sum() == 0:
        raise SystemExit(f"E5 FAILED: {a.gt_events} has no timed expert events")
    pred_ev = settings["events"]["R-full"]
    tau_c = settings["chosen"]["R-full"]["tau_c"]
    e5 = {}
    tol = cfg["eval"]["match_tolerance_s"]
    groups = [("main_V1-V4", gt[gt.pattern.isin(SCOPE)], True), ("all_recorded", gt, False)]
    if "complete" in gt:
        groups.append(("complete_subset", gt[gt.complete == True], True))  # noqa: E712
    for name, g, scoped in groups:
        vids = set(g.video_id)
        pred = [dict(video_id=e.video_id, t=e.t, pattern=e.pattern, material=e.material, obj_cat=e.obj.split("#")[0])
                for v in vids for e in trusted(pred_ev.get(v, []), tau_c) if not scoped or e.pattern in SCOPE]
        e5[name] = {lvl: match_events(g.to_dict("records"), pred, tol, lvl)
                    for lvl in ("time", "time+pattern", "time+object")}
    pd.DataFrame(e5["main_V1-V4"]["time"]["pairs"]).to_csv(R / f"e5_pairs{FT}.csv", index=False)
    for name in e5:
        for lvl in e5[name]:
            e5[name][lvl].pop("pairs", None)
    # precision above counts predictions only in videos with a recorded event; false alarms elsewhere are
    # reported separately: trusted events per test CN / HN video and the share of those videos with any
    for sub in ("CN", "HN"):
        ids = V[(V.split == "test") & (V.subset == sub)].video_id
        n_ev = [len(trusted(pred_ev.get(v, []), tau_c)) for v in ids]
        e5[f"false_alarms_{sub}"] = dict(n_videos=len(n_ev), events_per_video=float(np.mean(n_ev)) if n_ev else np.nan,
                                         video_rate=float(np.mean([n > 0 for n in n_ev])) if n_ev else np.nan)
    out["events"] = e5

json.dump(out, open(R / f"test_report{FT}.json", "w"), indent=2, default=float)
for key, r in report.items():
    print(f"\n== {key}  {r['set']}")
    print(pd.DataFrame(r["models"]).T.round(3).to_string())
print("\npaired AUROC differences:")
for k, d in paired.items():
    print(f"  {k}: {d['est']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}] {d['reading']}")
print("\ncoverage:\n", coverage.round(3).to_string())
print("\nshortcut (duration+FPS):", shortcut)
print(f"HN weight for *_wHN columns (supplementary): {W_HN:.2f}")
