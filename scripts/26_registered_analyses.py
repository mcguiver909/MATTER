"""Registered analyses that 11_evaluate.py does not make (pre-registration 12/07 §4, §7.5, §7.6, §7.8):

  G3  AUROC within material strata (rigid / contained liquid / surface liquid / other present)
  G5  AUROC within liquid-present / liquid-absent videos; the 'liquid present' indicator alone as a score
  G4  M0 and M4 (and R-full) on the same evaluable set (R-full not Unknown), with positives / negatives;
      'not computable' when one class is left
  G6  coverage cascade per subset: all -> tracked -> material observed -> θ exists -> candidate, and the
      risk–coverage curve over τ_C for R-full with its area (AURC, risk = 1 − AUROC on the evaluable videos)
  G9  --freeze: copies every 12/12 output (scores per model and seed, rule events, θ tables, settings, video table
      with scene / material ids, resolved config, code version) to results/frozen_<tag>/ with a SHA-256 manifest

  python scripts/26_registered_analyses.py $S --split val --fusion-tag cf
  python scripts/26_registered_analyses.py $S --split test --fusion-tag cf     # once, after the freeze
  python scripts/26_registered_analyses.py $S --freeze 1212 --fusion-tag cf

E3 (P vs HN + CN) throughout; fusion models: mean over seeds; rule engines: Unknown = 0 on the full set.
Outputs  results/registered_<split>{_tag}.json and .csv tables next to it.
"""
from __future__ import annotations
import hashlib
import json
import pickle
import shutil
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from _common import parser, setup, videos, load_all_series, wd, EVAL_SUBSETS, ROOT
from matter.engine.core import video_score, trusted, EXEMPT
from matter.eval.metrics import auroc, unknown_as_zero

MODELS_MAIN = ["M0", "M4", "M0+Liq", "M0+Mat4", "M0+Raw-q+", "M4-focal"]
RULES_MAIN = ["R-full", "R-agn", "R-pvb"]
MAT4 = ["rigid", "liquid_contained", "liquid_surface", "other"]
TOOLS = {"hand", "sponge", "cloth", "rag", "towel", "knife", "faucet", "stream of liquid"}


def mean_seed_auroc(y, per_seed: list) -> float:
    v = [auroc(y, s) for s in per_seed if s is not None and np.isfinite(s).all()]
    return float(np.mean(v)) if v else np.nan


def table(ids, y, sel, scores: dict, label: str) -> list[dict]:
    """AUROC of every model on the videos where sel is true; 'not computable' when one class is left."""
    ids, y, sel = np.asarray(ids), np.asarray(y), np.asarray(sel, bool)
    n_pos, n_neg = int(y[sel].sum()), int((1 - y[sel]).sum())
    rows = []
    for m, s in scores.items():
        if n_pos == 0 or n_neg == 0:
            a = "not computable"
        elif isinstance(s, list):
            a = mean_seed_auroc(y[sel], [x[sel] for x in s])
        else:
            a = auroc(y[sel], np.asarray(s)[sel])
        rows.append(dict(stratum=label, model=m, n_pos=n_pos, n_neg=n_neg, AUROC=a))
    return rows


def cascade(objs: list, th, tau_c: float, events: list, check_conf) -> str:
    """Last stage a video reaches: untracked / unobserved / no_theta / no_candidate / candidate."""
    obj = [o for o in objs if o.obj.split("#")[0] not in TOOLS]
    if not obj:
        return "untracked"
    seen = [o for o in obj if o.material not in EXEMPT and o.proxy in ("size", "level", "area3d", "area")
            and np.isfinite(o.q).sum() >= 2]
    if not seen:
        return "unobserved"
    if not any(any(k[:2] == (th.key_mat(o.material), o.proxy) for k in th.theta) for o in seen):
        return "no_theta"
    return "candidate" if trusted(events, tau_c) else "no_candidate"


def aurc(curve: pd.DataFrame) -> float:
    c = curve.dropna(subset=["risk"]).sort_values("coverage")
    if len(c) < 2 or c.coverage.max() - c.coverage.min() < 1e-9:
        return np.nan
    x, r = c.coverage.to_numpy(), c.risk.to_numpy()
    return float(np.sum((x[1:] - x[:-1]) * (r[1:] + r[:-1]) / 2) / (x.max() - x.min()))


def sha(f: Path) -> str:
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def freeze(cfg, tag: str, ft: str) -> Path:
    R, C, F = wd(cfg, "results"), wd(cfg, "calib"), wd(cfg, "features")
    out = R / f"frozen_{tag}"
    if out.exists():
        raise SystemExit(f"{out} exists: a freeze is written once (pick another tag)")
    out.mkdir(parents=True)
    files = ([R / f"fusion_scores_{t}{ft}.pkl" for t in ("e3", "e4")] + [R / "rule_scores.pkl", R / "rule_events.pkl",
             R / "rule_settings.csv"] + sorted(C.glob("thresholds_*")) + sorted(C.glob("sample_counts*.csv"))
             + [C / "method.txt", F / "rule_features.npz"] + sorted(F.glob(f"videomae_e*{ft}.npz")))
    man = []
    for f in files:
        if f.exists():
            dst = out / f.parent.name / f.name
            dst.parent.mkdir(exist_ok=True)
            shutil.copy2(f, dst)
            man.append(dict(file=str(dst.relative_to(out)), sha256=sha(dst), bytes=dst.stat().st_size))
    V = videos(cfg)
    cols = [c for c in ("video_id", "filename", "scene", "model", "view", "subset", "split", "materials_llm",
                        "patterns_llm", "materials_rule") if c in V]
    V[cols].to_csv(out / "videos.csv", index=False)
    import yaml
    (out / "config_resolved.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
    try:
        rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout)
    except OSError:
        rev, dirty = "", None
    json.dump(dict(tag=tag, git=rev, dirty=dirty, files=man), open(out / "MANIFEST.json", "w"), indent=2)
    print(f"frozen {len(man)} files -> {out} (git {rev[:8]}{' dirty' if dirty else ''})")
    return out


def main():
    ap = parser(__doc__)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--fusion-tag", default="")
    ap.add_argument("--freeze", default=None, help="tag: copy all outputs to results/frozen_<tag>/ and stop")
    a, cfg = setup(ap)
    FT = f"_{a.fusion_tag}" if a.fusion_tag else ""
    if a.freeze:
        freeze(cfg, a.freeze, FT)
        return
    R = wd(cfg, "results")
    V = videos(cfg)
    V = V[V.subset.isin(EVAL_SUBSETS) & (V.split == a.split)]
    rules = pd.read_pickle(R / "rule_scores.pkl")
    settings = pickle.load(open(R / "rule_events.pkl", "rb"))
    fus = pd.read_pickle(R / f"fusion_scores_e3{FT}.pkl")
    fr = np.load(wd(cfg, "features") / "rule_features.npz", allow_pickle=True)
    ri = {k: i for i, k in enumerate(fr["ids"])}
    V = V[V.video_id.isin(ri)]
    ids = V.video_id.tolist()
    y = (V.subset == "P").to_numpy(int)
    sub = V.subset.to_numpy()

    scores, raw = {}, {}
    for m in MODELS_MAIN:
        g = fus[(fus.model == m) & (fus.split == a.split)]
        if len(g):
            scores[m] = [gs.set_index("video_id").reindex(ids).score.to_numpy(float) for _, gs in g.groupby("seed")]
    for m in RULES_MAIN + [x for x in rules.model.unique() if x.endswith("-cnhn")]:
        g = rules[rules.model == m].set_index("video_id")
        if len(g):
            raw[m] = g.reindex(ids).score.to_numpy(float)
            scores[m] = unknown_as_zero(raw[m])
    liq1 = fr["liq1"][[ri[v] for v in ids]][:, 0] if "liq1" in fr.files else None
    mat4 = fr["mat4"][[ri[v] for v in ids]] if "mat4" in fr.files else None
    if liq1 is not None:
        scores["liquid-present indicator"] = liq1.astype(float)      # G5: the indicator alone as a score

    rows = table(ids, y, np.ones(len(ids), bool), scores, "all")
    if liq1 is not None:                                             # G5
        rows += table(ids, y, liq1 > 0.5, scores, "liquid present")
        rows += table(ids, y, liq1 < 0.5, scores, "liquid absent")
    if mat4 is not None:                                             # G3
        for j, name in enumerate(MAT4):
            rows += table(ids, y, mat4[:, j] > 0.5, scores, f"material: {name}")
    if "R-full" in raw:                                              # G4
        ev = np.isfinite(raw["R-full"])
        rows += table(ids, y, ev, {k: v for k, v in scores.items() if k in ("M0", "M4", "M0+Liq", "R-full")},
                      "R-full evaluable (same set)")
    T = pd.DataFrame(rows)

    # G6 cascade and risk–coverage
    data = load_all_series(cfg, ids)
    th = pickle.load(open(wd(cfg, "calib") / "thresholds_mat.pkl", "rb"))
    tc = settings["chosen"]["R-full"]["tau_c"]
    evs, cc = settings["events"].get("R-full", {}), settings["check_conf"].get("R-full", {})
    stage = {v: cascade(data[v]["objs"], th, tc, evs.get(v, []), cc.get(v, [])) if v in data else "untracked"
             for v in ids}
    order = ["untracked", "unobserved", "no_theta", "no_candidate", "candidate"]
    cas = []
    for s_ in ("P", "HN", "CN"):
        st = [stage[v] for v, x in zip(ids, sub) if x == s_]
        n = len(st)
        reach = {k: sum(order.index(x) >= order.index(k) for x in st) for k in order}
        cas.append(dict(subset=s_, all=n, tracked=reach["unobserved"], observed=reach["no_theta"],
                        theta=reach["no_candidate"], candidate=reach["candidate"],
                        stop_unobserved=st.count("unobserved"), stop_no_theta=st.count("no_theta"),
                        stop_no_candidate=st.count("no_candidate"), stop_untracked=st.count("untracked")))
    curve = []
    for t in sorted(set([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, tc])):
        sc = np.array([video_score(evs.get(v, []), cc.get(v, []), t)[0] for v in ids])
        ok = np.isfinite(sc)
        a_ev = auroc(y[ok], sc[ok]) if ok.sum() > 10 else np.nan
        curve.append(dict(tau_c=t, coverage=float(ok.mean()), n=int(ok.sum()), AUROC_evaluable=a_ev,
                          risk=1 - a_ev if np.isfinite(a_ev) else np.nan))
    curve = pd.DataFrame(curve)
    C = pd.DataFrame(cas)

    tag = f"{a.split}{FT}"
    T.to_csv(R / f"registered_auroc_{tag}.csv", index=False)
    C.to_csv(R / f"registered_cascade_{tag}.csv", index=False)
    curve.to_csv(R / f"registered_risk_coverage_{tag}.csv", index=False)
    json.dump(dict(split=a.split, n=len(ids), n_pos=int(y.sum()), AURC_R_full=aurc(curve), tau_c=tc,
                   cascade=cas), open(R / f"registered_{tag}.json", "w"), indent=2, default=float)
    pd.set_option("display.width", 200)
    print(T.pivot_table(index="model", columns="stratum", values="AUROC", aggfunc="first").round(3).to_string()
          if T.AUROC.map(lambda x: isinstance(x, float)).all() else T.to_string(index=False))
    print(T.drop_duplicates("stratum")[["stratum", "n_pos", "n_neg"]].to_string(index=False))
    print(C.to_string(index=False))
    print(curve.round(3).to_string(index=False), "\nAURC (R-full):", round(aurc(curve), 4))


if __name__ == "__main__":
    main()
