"""Human label check sheet (v3.16): the statements a first checker already labelled plus new ones, shuffled
together into one self-contained HTML page (docs/label_check_template.html). The page holds no answers: the
LLM / keyword labels and the first checker's answers stay in a separate key table."""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

TEMPLATE = Path(__file__).resolve().parents[2] / "docs" / "label_check_template.html"
_T = re.compile(r"(\d+(?:\.\d+)?)\s*(?:s\b|sec|second)", re.I)


def sha1(statement: str) -> str:
    return hashlib.sha1(str(statement).strip().encode("utf-8")).hexdigest()


def attach_statement(prev: pd.DataFrame, statements) -> pd.DataFrame:
    """A previous checker's answers may be stored by statement hash only (statement_sha1), so that no dataset
    text goes into git; recover the text from the server's statement table."""
    if "statement" in prev:
        return prev.assign(statement=prev.statement.astype(str).str.strip())
    by = {sha1(t): str(t).strip() for t in statements}
    return prev.assign(statement=prev.statement_sha1.map(by)).dropna(subset=["statement"])


def first_time(statement: str):
    """First time stamp written in an expert sentence ('at 1.6s', '4 seconds'), or None."""
    m = _T.search(statement or "")
    return float(m.group(1)) if m else None


def choose(S: pd.DataFrame, prev: pd.DataFrame, n: int = 200, seed: int = 0):
    """Return (picked, n_prev_missing). picked has the previously checked statements (prev_answer set) plus
    new ones: half LLM 'yes', half LLM 'no', spread evenly over generation models, all with fixed seed.
    S needs statement, llm_conservation, model; prev needs statement, 사람_보존위반."""
    S = S.drop_duplicates("statement").reset_index(drop=True)
    pv = prev.assign(statement=prev.statement.str.strip()).drop_duplicates("statement")
    old = S.merge(pv[["statement", "사람_보존위반"]].rename(columns={"사람_보존위반": "prev_answer"}),
                  on="statement", how="inner")
    missing = len(pv) - len(old)
    pool = S[~S.statement.isin(old.statement)]
    k = max(0, n - len(old))
    new = []
    for lab, want in (("yes", k // 2), ("no", k - k // 2)):
        d = pool[pool.llm_conservation == lab]
        models = sorted(d.model.dropna().unique())
        per = int(np.ceil(want / max(len(models), 1)))
        part = pd.concat([g.sample(min(len(g), per), random_state=seed) for _, g in d.groupby("model")]) if len(d) else d
        if len(part) < want:                       # a model ran short: fill from the rest of this label
            rest = d.drop(part.index)
            part = pd.concat([part, rest.sample(min(len(rest), want - len(part)), random_state=seed)])
        new.append(part.sample(min(want, len(part)), random_state=seed))
    new = pd.concat(new).assign(prev_answer="")
    picked = pd.concat([old, new], ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)
    picked["id"] = np.arange(1, len(picked) + 1)
    return picked, missing


def page(picked: pd.DataFrame, who: str, key: str, csv_name: str) -> str:
    """Self-contained HTML page: sentence (Korean + English), video file name, first time stamp, model."""
    items = [dict(id=int(r.id), ko=r.ko, en=r.statement, file=r.file, t=first_time(r.statement), model=r.model)
             for r in picked.itertuples()]
    html = TEMPLATE.read_text(encoding="utf-8")
    for a, b in (("__ITEMS__", json.dumps(items, ensure_ascii=False)), ("__N__", str(len(items))),
                 ("__WHO__", who), ("__KEY__", key), ("__CSV__", csv_name)):
        html = html.replace(a, b)
    return html
