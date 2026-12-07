"""Noun -> material table for nouns outside the lexicon (v3.16; replaces the CLIP crop fallback for liquids).
Collects every caption noun that build_prompts sends to SAM with material 'unknown', counts videos per noun and
subset, and asks the local LLM (Qwen3-8B, greedy) for one class per noun. Writes
  work/results/noun_materials_proposed.csv   noun, videos, per-subset counts, llm_class, proposed_material, final
The team fills / corrects 'final' (empty = take proposed_material), and the reviewed table is committed as
docs/noun_materials.csv. Captions are model input, so this uses no labels. GPU for the LLM (a few minutes);
--no-llm writes the counts only."""
import pandas as pd
from _common import parser, setup, videos, wd
from matter.perception.prompts import build_prompts
from matter.data.noun_materials import TO_MATERIAL, messages, parse, unknown_nouns

p = parser(__doc__)
p.add_argument("--model", default="Qwen/Qwen3-8B")
p.add_argument("--no-llm", action="store_true")
a, cfg = setup(p)

V = videos(cfg)
total, by_sub = unknown_nouns(V.caption.fillna(""), V.subset, build_prompts)
rows = [dict(noun=n, videos=c, **{f"n_{s}": int(by_sub.get(s, {}).get(n, 0)) for s in ("P", "HN", "CN", "P_out")})
        for n, c in total.most_common()]
T = pd.DataFrame(rows)
print(f"{len(T)} nouns outside the lexicon, in {int((V.caption.fillna('') != '').sum())} captions")
if len(T) and not a.no_llm:
    from matter.data.llm_labels import LLMLabeler
    llm = LLMLabeler(a.model, batch_size=16, max_new_tokens=6)
    T["llm_class"] = [parse(t) for t in llm.generate([messages(n) for n in T.noun])]
    T["proposed_material"] = T.llm_class.map(TO_MATERIAL)
    print(T.llm_class.value_counts().to_string())
T["final"] = ""
out = wd(cfg, "results") / "noun_materials_proposed.csv"
T.to_csv(out, index=False)
print("->", out)
print(T.head(40).to_string(index=False))
