"""Miss-review CSV for the second author's page (12/11 request): P videos where MATTER produced no verified
existence event, with what the pipeline saw at the expert time, so the miss can be classified by eye (MS1–MS7).
train/val only; test rows are refused.

Rows (one per video):
  1. the clear rigid appear/vanish statements of the 200-statement audit (--audit-nos) that are in train/val:
     all without a verified event + a few with one (--n-contrast, as contrast)
  2. filled to --n with random train/val RAVE videos without a verified event (seed in the log, audit_no empty)
Columns exactly as requested: row_id, video_file, split, subset, pattern, audit_no, expert_object, expert_time_s,
caption_nouns, object_in_caption, track_found, cand_near, occluder_track, verified, overlay_file, group,
expert_sentence. Also prints the funnel over all train+val RAVE videos.

  python scripts/52_miss_review_csv.py $S paths.work=./work_v1b measure.existence_check=v1b \\
      --key work/results/label_check_200_key.csv --out work_v1b/results/miss_review.csv
"""
from __future__ import annotations
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from _common import parser, setup, videos, load_all_series, wd, EVAL_SUBSETS

AUDIT_DEFAULT = "7,19,23,25,30,32,34,51,56,59,60,62,66,72,74,77,87,94,106,107,108,111,113,115,124,131,174,175,178,191,192,195,199"


def main():
    p = parser(__doc__)
    p.add_argument("--key", default=None, help="label_check_200_key.csv (id, statement, video_id); server only")
    p.add_argument("--audit-nos", default=AUDIT_DEFAULT)
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--n-contrast", type=int, default=4)
    p.add_argument("--n-both", type=int, default=10)
    p.add_argument("--seed", type=int, default=1211)
    p.add_argument("--rule", default="R-exist")
    p.add_argument("--out", default=None)
    a, cfg = setup(p)
    from matter.eval import rave as RV
    from matter.engine.core import trusted
    import yaml
    rng = np.random.default_rng(a.seed)
    V = videos(cfg)
    V = V[V.subset.isin(EVAL_SUBSETS)].set_index("video_id")
    S = pd.read_pickle(Path(cfg["paths"]["work"]) / "statements_llm.pkl")
    R_ = wd(cfg, "results")
    ev = pickle.load(open(R_ / "rule_events.pkl", "rb"))
    tau = ev["chosen"][a.rule]["tau_c"]
    events = ev["events"][a.rule]
    syn = RV.load_synonyms(Path("configs/rave_synonyms.yaml")) if Path("configs/rave_synonyms.yaml").exists() else {}

    def has_verified(vid):
        return any(e.source == "discrete" and e.pattern in RV.EXIST for e in trusted(events.get(vid, []), tau))

    # --- 1. audit statements
    key = pd.read_csv(a.key or R_ / "label_check_200_key.csv")
    nos = [int(x) for x in a.audit_nos.split(",") if x.strip()]
    K = key[key.id.isin(nos)].copy()
    K["split"] = K.video_id.map(V["split"])
    n_test = int((K.split == "test").sum())
    K = K[K.split.isin(["train", "val"])]
    print(f"audit statements: {len(nos)} given, {len(K)} in train/val, {n_test} in test (excluded), "
          f"{int(K.video_id.map(V.split).isna().sum())} not in the evaluated set")
    K["verified"] = K.video_id.map(has_verified).astype(int)
    pick = K[K.verified == 0].drop_duplicates("video_id")
    contrast = K[K.verified == 1].drop_duplicates("video_id")
    contrast = contrast.sample(min(a.n_contrast, len(contrast)), random_state=a.seed) if len(contrast) else contrast
    chosen = pd.concat([pick, contrast])
    chosen["audit_no"] = chosen.id
    # --- 2. fill with RAVE train/val videos without a verified event
    Vtv = V[V.split.isin(["train", "val"])].reset_index()
    rave = Vtv[RV.rave_mask(Vtv) & (Vtv.subset == "P")]
    pool = rave[~rave.video_id.isin(chosen.video_id) & ~rave.video_id.map(has_verified)]
    need = max(0, a.n - chosen.video_id.nunique())
    fill = pool.sample(min(need, len(pool)), random_state=a.seed)
    print(f"audit rows kept {chosen.video_id.nunique()} (no event {len(pick)}, contrast {len(contrast)}); "
          f"filled {len(fill)} random RAVE videos without an event (seed {a.seed})")
    ids = list(chosen.video_id) + list(fill.video_id)
    audit_of = dict(zip(chosen.video_id, chosen.audit_no))
    series = load_all_series(cfg, ids)
    gts = RV.gt_from_statements(S, ids)
    raw_dir = Path(cfg["paths"]["work"]) / "raw"
    rows = []
    for vid in ids:
        r = V.loc[vid]
        d = series.get(vid)
        sents = S[(S.video_id == vid) & S.llm_conservation.astype(str).str.lower().eq("yes")]
        sents = sents[sents.llm_patterns.map(lambda x: bool(set(RV.pattern_list(x)) & set(RV.EXIST)))]
        sent = sents.iloc[0] if len(sents) else None
        pats = RV.pattern_list(sent.llm_patterns) if sent is not None else []
        t_list = RV.parse_times(str(sent.statement)) if sent is not None else []
        t_exp = float(np.mean(t_list[0])) if t_list else np.nan
        obj = RV.norm_noun(sent.llm_object) if sent is not None and isinstance(sent.llm_object, str) else ""
        nouns = []
        if d is not None:
            nouns = sorted({o.obj.split("#")[0] for o in d["objs"]})
        if not nouns and (raw_dir / f"{vid}.pkl.gz").exists():
            import gzip
            with gzip.open(raw_dir / f"{vid}.pkl.gz", "rb") as g:
                nouns = sorted({t["prompt"] for t in pickle.load(g)["tracks"]})
        in_cap = "exact" if obj in nouns else ("synonym" if any(RV.object_match(n, frozenset([obj]), syn) for n in nouns) else "none") if obj else "none"
        track = "none"
        cand, occl = [], []
        if d is not None:
            for o in d["objs"]:
                name = o.obj.split("#")[0]
                if obj and (name == obj or RV.object_match(name, frozenset([obj]), syn)):
                    track = o.obj
                for x in o.disc:
                    if x.kind in ("vanish", "appear") and np.isfinite(t_exp) and abs(x.t - t_exp) <= 1.0:
                        res = getattr(x, "reason", "") or ("ok" if x.verified else "held")
                        cand.append(f"{name}:{x.kind}:{res.split('|')[0]}@{x.t:.1f}")
                        if res.startswith("occluded"):
                            occl.append(name)
        rows.append(dict(video_id=vid, video_file=Path(str(r.video_path)).name if pd.notna(r.video_path) else r.filename,
                         split=r.split, subset=r.subset, pattern="/".join(sorted(set(pats) & set(RV.EXIST))),
                         audit_no=audit_of.get(vid, ""), expert_object=obj, expert_time_s=round(t_exp, 2) if np.isfinite(t_exp) else "",
                         caption_nouns=";".join(nouns), object_in_caption=in_cap, track_found=track,
                         cand_near=";".join(cand), occluder_track=";".join(sorted(set(occl))) if occl else "",
                         verified=int(has_verified(vid)), overlay_file="", group="jayeon",
                         expert_sentence=str(sent.statement) if sent is not None else ""))
    D = pd.DataFrame(rows).sample(frac=1.0, random_state=a.seed).reset_index(drop=True)
    D.insert(0, "row_id", np.arange(1, len(D) + 1))
    both = rng.choice(D.index, size=min(a.n_both, len(D)), replace=False)
    D.loc[both, "group"] = "both"
    out = Path(a.out or R_ / "miss_review.csv")
    D.to_csv(out, index=False, encoding="utf-8")
    D.drop(columns=["expert_sentence", "video_id"]).to_csv(out.with_name(out.stem + "_noexpert.csv"), index=False,
                                                           encoding="utf-8")
    print(f"-> {out} ({len(D)} rows; group=both {len(both)}); a copy without the expert sentence next to it")

    # --- funnel over all train+val RAVE videos
    F = {}
    allr = rave.video_id.tolist()
    ser_all = load_all_series(cfg, allr)
    g_all = RV.gt_from_statements(S, allr)
    F["RAVE videos (train+val)"] = len(allr)
    stage = dict(obj_in_caption=0, track=0, cand_near=0, verified_near=0)
    reasons = {}
    for vid in allr:
        d = ser_all.get(vid)
        if d is None or vid not in g_all:
            continue
        nouns_v = {o.obj.split("#")[0] for o in d["objs"]}
        any_obj = any((n & {RV.norm_noun(x) for x in nouns_v}) or any(RV.object_match(nv, n, syn) for nv in nouns_v)
                      for *_, n in g_all[vid])
        if not any_obj:
            continue
        stage["obj_in_caption"] += 1
        stage["track"] += 1
        near = [x for o in d["objs"] for x in o.disc if x.kind in ("vanish", "appear") and
                any(a0 - 1 <= x.t <= b0 + 1 for a0, b0, *_ in g_all[vid])]
        if not near:
            continue
        stage["cand_near"] += 1
        for x in near:
            k_ = (getattr(x, "reason", "") or ("ok" if x.verified else "held")).split("|")[0]
            reasons[k_] = reasons.get(k_, 0) + 1
        if any(x.verified for x in near):
            stage["verified_near"] += 1
    print("funnel (RAVE train+val, counts):", F, stage)
    print("hold reasons of candidates within ±1 s of an expert time:", dict(sorted(reasons.items(), key=lambda kv: -kv[1])))


if __name__ == "__main__":
    main()
