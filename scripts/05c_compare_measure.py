"""Compare two measurement folders video by video (e.g. pilot before / after the measurement fixes).

  python scripts/05c_compare_measure.py $S --a series_pilot_v1 --b series_pilot_v2

Per video: objects, q_ok (share of present rigid / liquid samples with a measured quantity), background
failure, Unknown share, level samples measured, pour relations; for the new folder also the common-mode
share, scale-fallback uses, merged containers, missed-pour reason and the reasons levels were not read.
Writes work/results/compare_<a>_vs_<b>.csv.
"""
from collections import Counter
import numpy as np
import pandas as pd
from _common import parser, setup, videos, work_dir
from matter.pipeline import load

p = parser(__doc__)
p.add_argument("--a", required=True, help="baseline folder under work/")
p.add_argument("--b", required=True, help="new folder under work/")
a, cfg = setup(p)


def summary(d):
    objs = d["objs"]
    qm = [o for o in objs if o.material in ("rigid", "liquid")]
    pres = sum(int(o.present.sum()) for o in qm)
    meas = sum(int((o.present & np.isfinite(o.q)).sum()) for o in qm)
    liq = [o for o in objs if o.material == "liquid"]
    st = d["stats"]
    return dict(obj=len(objs), q_ok=meas / pres if pres else np.nan, bgF=st.get("bg_fail_ratio", np.nan),
                unk=st.get("unknown_ratio", np.nan),
                level_n=sum(int(np.isfinite(o.q).sum()) for o in liq),
                pour=sum(1 for r in d.get("relations", []) if r["kind"] == "pour"),
                cm=st.get("common_mode_ratio", np.nan), fb=st.get("scale_fallback_used", np.nan),
                merged=st.get("containers_merged", np.nan), miss=st.get("pour_miss"),
                reasons=st.get("level_reasons"))


V = videos(cfg).set_index("video_id")
fa, fb = work_dir(cfg, a.a), work_dir(cfg, a.b)
rows, reasons = [], Counter()
for f in sorted(fb.glob("*.pkl")):
    vid = f.stem
    g = fa / f.name
    if not g.exists():
        continue
    A, B = summary(load(g)), summary(load(f))
    if B["reasons"]:
        reasons.update(B["reasons"])
    name = str(V.loc[vid, "filename"]) if vid in V.index and "filename" in V.columns else vid
    rows.append(dict(video=name[:34], subset=V.loc[vid, "subset"] if vid in V.index else "",
                     obj_a=A["obj"], obj_b=B["obj"], q_ok_a=A["q_ok"], q_ok_b=B["q_ok"], bgF_a=A["bgF"],
                     bgF_b=B["bgF"], unk_a=A["unk"], unk_b=B["unk"], level_a=A["level_n"], level_b=B["level_n"],
                     pour_a=A["pour"], pour_b=B["pour"], common_mode=B["cm"], fallback=B["fb"],
                     merged=B["merged"], pour_miss=B["miss"]))
T = pd.DataFrame(rows)
if T.empty:
    raise SystemExit(f"no videos in both {fa} and {fb}")
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
print(T.round(2).to_string(index=False))
num = T.select_dtypes("number")
print("\nmean:", " ".join(f"{c}={num[c].mean():.2f}" for c in num.columns))
tot = sum(reasons.values())
if tot:
    print("level not read / read, new folder:", ", ".join(f"{k} {v} ({v / tot:.0%})" for k, v in reasons.most_common() if v))
out = work_dir(cfg, "results") / f"compare_{a.a}_vs_{a.b}.csv"
T.to_csv(out, index=False)
print("->", out)
