"""E5 ground-truth events from the experts' statements (plan §5.2 "사건 단위 평가").

For every in-scope conservation statement (LLM extraction, or keyword rules if 02b was not run) of the chosen
split: representative time = first timestamp in the statement ("at 2.2s", "1.2s-4.5s", "at 3 seconds"),
pattern = first extracted pattern, obj_cat = extracted object noun (lexicon noun if one matches). Statements
without a timestamp are kept with t empty and counted as unevaluable. These are "recorded events" (the expert
text may miss events); a complete-annotation subset can be marked with --complete (CSV of video_ids)."""
import re
import numpy as np
import pandas as pd
from _common import parser, setup, videos, work_dir, wd
from matter.perception.prompts import NOUN2MAT

p = parser(__doc__)
p.add_argument("--split", default="test")
p.add_argument("--complete", default=None)
a, cfg = setup(p)
V = videos(cfg)
V = V[(V.split == a.split) & (V.subset == "P")]
f = work_dir(cfg) / "statements_llm.pkl"
S = pd.read_pickle(f if f.exists() else work_dir(cfg) / "statements.pkl")
if "llm_conservation" in S:
    S = S[(S.llm_conservation == "yes") & S.llm_material.isin(["rigid", "liquid"])]
    S = S.assign(pat=S.llm_patterns.map(lambda l: l[0] if len(l) else None), obj=S.llm_object)
else:
    S = S[S.conservation & S.material.isin(["rigid", "liquid"])]
    S = S.assign(pat=S.patterns.map(lambda l: l[0] if len(l) else None), obj="")
S = S[S.video_id.isin(V.video_id)]
TS = re.compile(r"(\d+(?:\.\d+)?)\s*(?:s\b|sec|seconds?)")
nouns = sorted(NOUN2MAT, key=len, reverse=True)


def obj_cat(stmt, obj):
    for n in nouns:
        if re.search(rf"\b{re.escape(n)}", f"{obj} {stmt}", re.I):
            return n
    return (obj or "").split()[-1].lower() if obj else None


rows = []
for r in S.itertuples():
    ts = [float(x) for x in TS.findall(r.statement) if float(x) < 30]
    rows.append(dict(video_id=r.video_id, t=ts[0] if ts else np.nan, pattern=r.pat,
                     obj_cat=obj_cat(r.statement, r.obj), material=getattr(r, "llm_material", getattr(r, "material", None)),
                     statement=r.statement))
G = pd.DataFrame(rows)
if a.complete:
    done = set(pd.read_csv(a.complete).video_id)
    G["complete"] = G.video_id.isin(done)
f = wd(cfg, "results") / f"gt_events_{a.split}.csv"
G.dropna(subset=["t"]).to_csv(f, index=False)
print(f"{len(G)} statements, {int(G.t.notna().sum())} with a timestamp ({int(G.t.isna().sum())} unevaluable) -> {f}")
