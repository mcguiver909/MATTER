"""Diagnostic analyses (plan §5.3 진단 분석, §5.4 H4–H5). All on the test split after the freeze.
  1. detected violation rate R_m per generation model × material (× pattern): videos with >= 1 trusted R-full
     event of that material at τ_video / evaluable videos where that material appears ("detected", not true rates)
  2. H4: scene-bootstrap 95% CI of the difference in R_m between every pair of generation models, per material
  3. liquid scenes: videos with pour / wipe relations by subset; false alarms on CN pour / wipe videos, R-mat vs R-full
  4. false alarms on CN liquid and plume videos: R-agn vs R-mat (plume is out of scope; illustrates the failure)
  5. measurement failure vs expert severity (P videos): Unknown rate, background failure, rigid RANSAC reject ratio
  6. H5 best-of-N: per source scene with >= 2 generated videos, does the lowest R-full score pick a CN video more
     often than chance?
"""
import json
import pickle
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from _common import parser, setup, videos, load_all_series, wd, EVAL_SUBSETS
from matter.engine.core import trusted

p = parser(__doc__)
p.add_argument("--split", default="test")
p.add_argument("--n-boot", type=int, default=1000)
a, cfg = setup(p)
V = videos(cfg)
V = V[(V.split == a.split) & V.subset.isin(EVAL_SUBSETS)]
R = wd(cfg, "results")
rs = pd.read_pickle(R / "rule_scores.pkl")
ev = pickle.load(open(R / "rule_events.pkl", "rb"))
ch = ev["chosen"]
data = load_all_series(cfg, V.video_id)
V = V[V.video_id.isin(data)]
out = {}
full = rs[rs.model == "R-full"].set_index("video_id")
tau_c, tau_v = ch["R-full"]["tau_c"], ch["R-full"]["tau_video"]
GROUP = {"liquid_surface": "liquid"}

# 1–2 detected rates
rows = []
for r in V.itertuples():
    objs = data[r.video_id]["objs"]
    mats = {GROUP.get(o.material, o.material) for o in objs}
    s = full.score.get(r.video_id, np.nan)
    evs = trusted(ev["events"]["R-full"].get(r.video_id, []), tau_c)
    for m in ("rigid", "liquid", "deformable"):
        if m not in mats or not np.isfinite(s):
            continue
        hit = s >= tau_v and any(GROUP.get(e.material, e.material) == m for e in evs)
        pats = {e.pattern for e in evs if GROUP.get(e.material, e.material) == m} if hit else set()
        rows.append(dict(video_id=r.video_id, scene=r.scene, gen_model=r.model, material=m, detected=hit,
                         **{p_: p_ in pats for p_ in ("V1", "V2", "V3", "V4", "V5", "V6")}))
D = pd.DataFrame(rows)
if len(D):
    out["R_m"] = D.groupby(["gen_model", "material"]).detected.agg(["mean", "size"]).reset_index().to_dict("records")
    out["R_m_pattern"] = D.groupby(["gen_model", "material"])[["V1", "V2", "V3", "V4", "V5", "V6"]].mean().reset_index().to_dict("records")
    rng = np.random.default_rng(0)
    h4 = []
    for m, g in D.groupby("material"):
        models = sorted(g.gen_model.unique())
        scenes = g.scene.unique()
        by_scene = {s: g[g.scene == s] for s in scenes}
        boots = []
        for _ in range(a.n_boot):
            b = pd.concat([by_scene[s] for s in rng.choice(scenes, len(scenes))])
            boots.append(b.groupby("gen_model").detected.mean())
        B = pd.DataFrame(boots)
        for i, x in enumerate(models):
            for y in models[i + 1:]:
                d = (B[x] - B[y]).dropna()
                est = g[g.gen_model == x].detected.mean() - g[g.gen_model == y].detected.mean()
                lo, hi = (float(d.quantile(.025)), float(d.quantile(.975))) if len(d) else (np.nan, np.nan)
                h4.append(dict(material=m, a=x, b=y, diff=est, lo=lo, hi=hi, excludes_zero=bool(lo > 0 or hi < 0)))
    out["H4_pairwise"] = h4

# 3 liquid scenes and 4 FP analysis
def has_rel(v, k):
    return any(r["kind"] == k for r in data[v].get("relations", []))


def fp(model, ids):
    g = rs[(rs.model == model) & rs.video_id.isin(ids)]
    thr = ch[model]["tau_video"]
    return dict(n=int(len(g)), false_alarms=int((g.score.fillna(0) >= thr).sum()))


cn = V[V.subset == "CN"]
out["liquid_scenes"] = {k: V[V.video_id.map(lambda v: has_rel(v, k))].subset.value_counts().to_dict() for k in ("pour", "wipe")}
pw = cn[cn.video_id.map(lambda v: has_rel(v, "pour") or has_rel(v, "wipe"))].video_id
out["CN_pour_wipe_false_alarms"] = {m: fp(m, pw) for m in ("R-mat", "R-full")}
liq = cn[cn.video_id.map(lambda v: any(o.material.startswith("liquid") for o in data[v]["objs"]))].video_id
plume = cn[cn.video_id.map(lambda v: any(o.material == "plume" for o in data[v]["objs"]))].video_id
out["CN_liquid_false_alarms"] = {m: fp(m, liq) for m in ("R-agn", "R-mat")}
out["CN_plume_false_alarms"] = {m: fp(m, plume) for m in ("R-agn", "R-mat")}

# 5 measurement failure vs severity
P = V[V.subset == "P"].copy()
P["unknown"] = P.video_id.map(lambda v: not np.isfinite(full.score.get(v, np.nan)))
for k in ("bg_fail_ratio", "rigid_reject_ratio", "unknown_ratio"):
    P[k] = P.video_id.map(lambda v: data[v]["stats"].get(k, np.nan))
sev = pd.to_numeric(P.severity, errors="coerce")
out["failure_vs_severity"] = {k: dict(zip(("rho", "p"), map(float, spearmanr(sev, P[k], nan_policy="omit"))))
                              for k in ("unknown", "bg_fail_ratio", "rigid_reject_ratio", "unknown_ratio")}
out["unknown_rate_by_severity"] = P.groupby(sev).unknown.mean().to_dict()

# 6 best-of-N
picks, chance = [], []
for s, g in V.groupby("scene"):
    g = g[g.video_id.isin(full.index)]
    if len(g) < 2:
        continue
    sc = g.video_id.map(lambda v: full.score.get(v, np.nan)).fillna(0).to_numpy()
    picks.append(g.subset.iloc[int(np.argmin(sc))] == "CN")
    chance.append(float((g.subset == "CN").mean()))
out["H5_best_of_N"] = dict(scenes=len(picks), pick_is_CN=float(np.mean(picks)) if picks else None,
                           chance=float(np.mean(chance)) if chance else None)
json.dump(out, open(R / f"diagnostics_{a.split}.json", "w"), indent=2, default=float)
print(json.dumps({k: out[k] for k in ("liquid_scenes", "CN_pour_wipe_false_alarms", "CN_liquid_false_alarms",
                                      "CN_plume_false_alarms", "H5_best_of_N")}, indent=2, default=float))
