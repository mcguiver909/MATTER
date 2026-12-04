"""Extract statement labels from the experts' explanations with a local LLM (GPU, ~20–30 min for 12,946
statements on one RTX 3090). Writes work/statements_llm.pkl; 02_labels_and_splits.py then uses these labels
(keyword rules stay as the comparison). Agreement between LLM and keyword rules is printed."""
import pandas as pd
from _common import parser, setup, work_dir
from matter.data.labels import rule_labels
from matter.data.llm_labels import LLMLabeler

p = parser(__doc__)
p.add_argument("--model", default="Qwen/Qwen3-8B")
p.add_argument("--batch-size", type=int, default=32)
a, cfg = setup(p)
idx = pd.read_pickle(work_dir(cfg) / "index.pkl")
S, _ = rule_labels(idx)
lab = LLMLabeler(a.model, a.batch_size).label(S.statement.tolist())
S = pd.concat([S.reset_index(drop=True), pd.DataFrame(lab)], axis=1)
S.to_pickle(work_dir(cfg) / "statements_llm.pkl")
both = pd.crosstab(S.conservation.map({True: "rule yes", False: "rule no"}), S.llm_conservation)
print(both, "\nLLM material among 'yes':\n", S[S.llm_conservation == "yes"].llm_material.value_counts())
