"""Small human check of the LLM label extraction (optional, ~20 min): 40 statements, stratified 20 LLM-'yes' /
20 LLM-'no' (balanced over the five generation models), with a Korean translation by the same LLM.
The checker fills one column (사람_보존위반 Y/N/모름) without seeing the LLM answer, which sits in a hidden
column; 15_review_stats.py --check then reports accuracy, precision, recall and κ against the human answer
(and the keyword rules' accuracy on the same 40)."""
import numpy as np
import pandas as pd
from _common import parser, setup, work_dir, wd
from matter.data.llm_labels import LLMLabeler

p = parser(__doc__)
p.add_argument("--n", type=int, default=40)
p.add_argument("--model", default="Qwen/Qwen3-8B")
a, cfg = setup(p)
S = pd.read_pickle(work_dir(cfg) / "statements_llm.pkl")
idx = pd.read_pickle(work_dir(cfg) / "index.pkl").set_index("video_id")
S["model"] = S.video_id.map(idx["model"])
rng = np.random.default_rng(0)
take = []
for lab, k in (("yes", a.n // 2), ("no", a.n - a.n // 2)):
    d = S[S.llm_conservation == lab]
    take.append(d.groupby("model", group_keys=False).apply(lambda g: g.sample(min(len(g), max(1, k // 5)), random_state=0))
                 .sample(min(k, len(d)), random_state=0))
C = pd.concat(take).sample(frac=1, random_state=0).reset_index(drop=True)
C["statement_한국어"] = LLMLabeler(a.model).translate_ko(C.statement.tolist())
C["video_path"] = C.video_id.map(idx["video_path"])
C["no"] = np.arange(1, len(C) + 1)
out = C[["no", "statement_한국어", "statement", "video_path", "video_id"]].assign(**{"사람_보존위반(Y/N/모름)": "", "메모": ""})
hidden = C[["no", "llm_conservation", "llm_material", "conservation"]].rename(columns={"conservation": "rule_conservation"})
f = wd(cfg, "results") / "llm_label_check_40.xlsx"
with pd.ExcelWriter(f) as xw:
    pd.DataFrame({"작성 방법": [
        "각 문장(전문가 설명)이 '물체나 액체의 양이 원인 없이 바뀜'(사라짐·생김·줄어듦·늘어남·사라졌다 돌아옴·붓는데 그대로)을",
        "말하는지 Y / N / 모름 으로만 적으세요. 움직임·관통·조명·모양·손가락 변형은 N. 애매하면 영상(video_path)을 보거나 '모름'.",
        "답(정답 비교용 열)은 'answers' 시트에 숨겨져 있으니 다 채운 뒤에 보세요."]}).to_excel(xw, "작성 방법", index=False)
    out.to_excel(xw, "확인", index=False)
    hidden.to_excel(xw, "answers", index=False)
from openpyxl import load_workbook  # noqa: E402
from openpyxl.styles import Alignment  # noqa: E402
from openpyxl.worksheet.datavalidation import DataValidation  # noqa: E402
wb = load_workbook(f)
ws = wb["확인"]
for col, w in zip("ABCDEFG", (5, 60, 60, 30, 12, 12, 24)):
    ws.column_dimensions[col].width = w
for row in ws.iter_rows(min_row=1):
    for c in row:
        c.alignment = Alignment(wrap_text=True, vertical="top")
dv = DataValidation(type="list", formula1='"Y,N,모름"', allow_blank=True)
ws.add_data_validation(dv)
dv.add(f"F2:F{ws.max_row}")
ws.freeze_panes = "B2"
wb["answers"].sheet_state = "hidden"
wb["작성 방법"].column_dimensions["A"].width = 120
wb.save(f)
print("->", f)
