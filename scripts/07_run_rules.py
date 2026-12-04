"""Rule ladder R-agn -> R-mat-obs -> R-mat -> R-full and the PVBench-derived baseline R-pvb on all videos.

τ_C ∈ {0.3, 0.5, 0.7} is chosen per variant on validation (P vs negatives, AUROC with Unknown = 0),
τ_video at FPR <= 10% on CN-val. Test labels are never used here.
"""
import pickle
import numpy as np
import pandas as pd
from _common import parser, setup, videos, load_all_series, work_dir
from matter.engine.rules import run_variant, pvb_video_score, pvb_r09, pvb_r21
from matter.eval.metrics import auroc, unknown_as_zero, threshold_at_fpr

a, cfg = setup(parser(__doc__))
V = videos(cfg)
V = V[V.subset.isin(["P", "HN", "CN"])]
data = load_all_series(cfg, V.video_id)
V = V[V.video_id.isin(data)].copy()
V["y"] = (V.subset == "P").astype(int)
series_by_video = {v: data[v]["objs"] for v in V.video_id}
TH = {n: pickle.load(open(work_dir(cfg, "calib") / f"thresholds_{n}.pkl", "rb")) for n in ("agn", "pooled", "mat")}
fam = {"R-agn": "agn", "R-mat-obs": "pooled", "R-mat": "mat", "R-full": "mat"}
val = V[V.split == "val"]
rows, chosen, events = [], {}, {}
for name, f in fam.items():
    best = None
    for tc in cfg["engine"]["tau_c_candidates"]:
        res = run_variant(name, {v: series_by_video[v] for v in val.video_id}, TH[f], cfg, tc)
        s = unknown_as_zero([res[v]["score"] for v in val.video_id])
        auc = auroc(val.y, s)
        if best is None or auc > best[1]:
            best = (tc, auc)
    tc = best[0]
    res = run_variant(name, series_by_video, TH[f], cfg, tc)
    cn_val = [res[v]["score"] for v in V[(V.split == "val") & (V.subset == "CN")].video_id]
    tau_v = threshold_at_fpr(unknown_as_zero(cn_val), cfg["engine"]["target_fpr_cn"])
    chosen[name] = dict(tau_c=tc, tau_video=tau_v, val_auroc=best[1])
    for v in V.video_id:
        r = res[v]
        rows.append(dict(video_id=v, model=name, score=r["score"], unknown=not np.isfinite(r["score"]),
                         n_windows=r["coverage"]["n_windows"], n_trusted=r["coverage"]["n_trusted"],
                         checkable="|".join(sorted(r["checkable"]))))
    events[name] = {v: res[v]["events"] for v in V.video_id}
    print(f"{name}: tau_C={tc}, tau_video={tau_v:.3f}, val AUROC={best[1]:.3f}")
# R-pvb (PVBench R09 + R21, commit 2fe76a9 logic)
for v in V.video_id:
    pv = data[v]["pvb"]
    sc = pvb_video_score(pvb_r09(pv["boxes_px"], pv["frame_area"]), pvb_r21(pv["areas_px"]))
    rows.append(dict(video_id=v, model="R-pvb", score=sc, unknown=not np.isfinite(sc)))
out = pd.DataFrame(rows).merge(V[["video_id", "scene", "subset", "split", "y", "model"]]
                               .rename(columns={"model": "gen_model"}), on="video_id", how="left")
out.to_pickle(work_dir(cfg, "results") / "rule_scores.pkl")
pickle.dump(dict(chosen=chosen, events=events), open(work_dir(cfg, "results") / "rule_events.pkl", "wb"))
print(chosen)
