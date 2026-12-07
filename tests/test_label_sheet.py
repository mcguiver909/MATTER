import json
import re

import pandas as pd

from matter.data.label_sheet import choose, first_time, page


def _data():
    rows = []
    for m in ["A", "B", "C", "D", "E"]:
        for i in range(60):
            rows.append(dict(statement=f"{m} statement {i} at {i % 7}.5s", model=m, file=f"{m}{i}.mp4",
                             llm_conservation="yes" if i % 3 == 0 else "no"))
    S = pd.DataFrame(rows)
    prev = S.sample(40, random_state=1)[["statement"]].assign(사람_보존위반="Y")
    prev["statement"] = prev.statement + "  "                       # stray spaces from a CSV round trip
    return S, prev


def test_choose_keeps_previous_and_balances():
    S, prev = _data()
    P, missing = choose(S, prev, n=200)
    assert missing == 0 and len(P) == 200 and P.statement.is_unique
    assert (P.prev_answer != "").sum() == 40
    new = P[P.prev_answer == ""]
    assert (new.llm_conservation == "yes").sum() == 80
    assert new.model.value_counts().max() - new.model.value_counts().min() <= 2
    assert list(P.id) == list(range(1, 201))
    assert choose(S, prev, n=200)[0].statement.tolist() == P.statement.tolist()   # fixed seed


def test_page_has_no_answers():
    S, prev = _data()
    P, _ = choose(S, prev, n=60)
    P["ko"] = P.statement
    html = page(P, "jayeon", "k", "out.csv")
    items = json.loads(re.search(r"const ITEMS = (\[.*?\]);", html, re.S).group(1))
    assert len(items) == 60 and set(items[0]) == {"id", "ko", "en", "file", "t", "model"}
    assert "__" not in html.replace("__proto__", "") and "llm" not in html.lower()


def test_first_time():
    assert first_time("at 1.6s the ice") == 1.6 and first_time("4 seconds later") == 4.0
    assert first_time("no time here") is None


def test_previous_answers_by_hash():
    from matter.data.label_sheet import attach_statement, sha1
    S, prev = _data()
    hashed = pd.DataFrame({"statement_sha1": prev.statement.map(sha1), "사람_보존위반": "Y"})
    back = attach_statement(hashed, S.statement)
    assert len(back) == 40 and set(back.statement) <= set(S.statement)
    P, missing = choose(S, back, n=200)
    assert missing == 0 and (P.prev_answer != "").sum() == 40


def test_noun_materials_parse_and_count():
    from matter.data.noun_materials import TO_MATERIAL, parse, unknown_nouns
    assert parse(" food") == "food" and parse("Liquid.") == "liquid" and parse("I think") == "ambiguous"
    assert TO_MATERIAL["food"] == "deformable" and TO_MATERIAL["part"] == "unknown"

    def build(cap):
        objs = cap.split()
        return {"objects": objs, "material": {o: ("liquid" if o == "water" else "unknown") for o in objs}}
    total, by = unknown_nouns(["water chicken chicken", "chicken sink", ""], ["P", "CN", "CN"], build)
    assert total == {"chicken": 2, "sink": 1} and by["P"]["chicken"] == 1


def test_noun_table_overrides_clip_material(tmp_path):
    from matter.data.noun_materials import load_table, resolve_materials
    f = tmp_path / "t.csv"
    f.write_text("﻿noun,material,reason\nsink,unknown,배경\nlemonade,liquid,\nchicken,deformable,\n", encoding="utf-8")
    tab = load_table(f)
    stored = {"cup": "rigid", "sink": "liquid", "chicken": "liquid", "lemonade": "unknown", "liquid": "liquid",
              "gizmo": "rigid"}
    out, ch = resolve_materials(stored, ["cup", "sink", "chicken", "lemonade", "liquid", "gizmo"],
                                {"cup": "rigid"}, tab)
    assert out["cup"] == "rigid" and out["sink"] == "unknown" and out["chicken"] == "deformable"
    assert out["lemonade"] == "liquid" and out["liquid"] == "liquid"
    assert out["gizmo"] == "unknown"                     # not in the table -> not audited (CLIP no longer decides)
    assert ch["sink"] == ("liquid", "unknown") and "cup" not in ch


def test_repo_noun_table_is_valid():
    from matter.data.noun_materials import load_table
    tab = load_table("docs/noun_materials.csv")
    assert len(tab) > 1000 and tab["shot"] == "unknown" and tab["sink"] == "unknown"
    assert sorted(n for n, m in tab.items() if m == "liquid") == sorted(
        "ale beverage champagne cocktail cola drink lemonade vinegar whiskey".split())
