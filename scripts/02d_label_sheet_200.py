"""Label sheet for the 200-statement human check (v3.16, second checker). The 40 statements the first checker
already labelled are mixed in with 160 new ones (half LLM 'yes', half LLM 'no', even over the five generation
models, seed 0), so the 40 shared items also give a two-person agreement. Writes
  work/results/label_check_200_<who>.html   one page for the checker (open in Chrome; no answers inside)
  work/results/label_check_200_key.csv      LLM / keyword labels and the first checker's answers (do not send)
The checker sends back the CSV the page saves; then
  python scripts/15_review_stats.py $S --check-csv <that csv> --prev-csv <first checker's csv>
GPU for the Korean translation of the new sentences (Qwen3-8B, a few minutes); --no-translate shows English only."""
import pandas as pd
from _common import parser, setup, work_dir, wd
from matter.data.label_sheet import attach_statement, choose, page

p = parser(__doc__)
p.add_argument("--prev-csv", default="docs/label_check_40_hyejin.csv",
               help="first checker's answers: statement or statement_sha1, 사람_보존위반[, statement_ko]")
p.add_argument("--n", type=int, default=200)
p.add_argument("--who", default="jayeon", help="checker name, used in the file names and the page title")
p.add_argument("--model", default="Qwen/Qwen3-8B")
p.add_argument("--no-translate", action="store_true")
a, cfg = setup(p)

S = pd.read_pickle(work_dir(cfg) / "statements_llm.pkl")
idx = pd.read_pickle(work_dir(cfg) / "index.pkl").set_index("video_id")
S["model"] = S.video_id.map(idx["model"])
S["file"] = S.video_id.map(idx["filename"])
S["statement"] = S.statement.str.strip()
prev = attach_statement(pd.read_csv(a.prev_csv, encoding="utf-8-sig"), S.statement)
picked, missing = choose(S, prev, n=a.n)
print(f"previous items found: {(picked.prev_answer != '').sum()} (not found: {missing}); new: {(picked.prev_answer == '').sum()}")

ko = dict(zip(prev.statement, prev["statement_ko"].fillna(""))) if "statement_ko" in prev else {}
picked["ko"] = picked.statement.map(ko).fillna("")
todo = picked.ko == ""
if todo.any() and not a.no_translate:
    from matter.data.llm_labels import LLMLabeler
    picked.loc[todo, "ko"] = LLMLabeler(a.model).translate_ko(picked.loc[todo, "statement"].tolist())
picked.loc[picked.ko == "", "ko"] = picked.loc[picked.ko == "", "statement"]

out = wd(cfg, "results")
csv_name = f"MATTER_라벨확인_{len(picked)}_{a.who}.csv"
(out / f"label_check_{len(picked)}_{a.who}.html").write_text(
    page(picked, a.who, f"matter_check{len(picked)}_{a.who}", csv_name), encoding="utf-8")
picked[["id", "statement", "video_id", "model", "llm_conservation", "llm_material", "conservation", "prev_answer"]] \
    .rename(columns={"conservation": "rule_conservation"}).to_csv(out / f"label_check_{len(picked)}_key.csv", index=False)
print("->", out / f"label_check_{len(picked)}_{a.who}.html")
print("->", out / f"label_check_{len(picked)}_key.csv  (keep on the server; do not send to the checker)")
print("LLM yes share:", round(float((picked.llm_conservation == "yes").mean()), 3),
      "| per model:", picked.model.value_counts().to_dict())
