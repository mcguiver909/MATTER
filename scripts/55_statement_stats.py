"""Counts only (no sentences printed): how expert statements describe violations, train+val.

  - vanish/appear (V1/V2), transformation ("turns into", "becomes", "replaced by"), object-in-hand, body part
  - by subset P / HN (CN has no statements), video-level (any statement of the video matches)

Writes <work>/results/statement_stats.md. Test split excluded. Safe to share (numbers only).
"""
import re
from pathlib import Path

import pandas as pd

from _common import parser, setup, videos  # noqa: E402  (puts repo root on sys.path)
from matter.data.labels import PATTERNS, OBJECT_IN_HAND, BODY  # noqa: E402

TRANSFORM = re.compile(
    r"\b(turn(s|ed|ing)? into|becom(e|es|ing)? (a|an|the) \w+|chang(e|es|ed|ing) (into|to a|to an)|morph\w*|"
    r"transform\w*|replac(ed|es) (by|with)|(is|was|becomes?) (now )?(a|an) (different|another)|"
    r"(different|another|new) (object|item|utensil|tool)|switch(es|ed)? (to|into|between)|"
    r"(shape|form) (of the \w+ )?chang\w*|chang(e|es|ed|ing) (its )?(shape|form|identity|color|colour))\b", re.I)
HAND_SCENE = re.compile(r"\b(hand|hands|finger\w*|grip\w*|grasp\w*|holding|held|picks? up|puts? down)\b", re.I)


def main():
    p = parser("statement pattern counts")
    a, cfg = setup(p)
    V = videos(cfg)
    V = V[V.split.isin(["train", "val"])].set_index("video_id")
    S = pd.read_pickle(Path(cfg["paths"]["work"]) / "statements_llm.pkl")
    S = S[S.video_id.isin(V.index)].copy()
    S["subset"] = S.video_id.map(V["subset"])
    txt = S["statement"].astype(str)
    S["v1"] = txt.map(lambda s: bool(PATTERNS["V1"].search(s)))
    S["v2"] = txt.map(lambda s: bool(PATTERNS["V2"].search(s)))
    S["transform"] = txt.map(lambda s: bool(TRANSFORM.search(s)))
    S["in_hand"] = txt.map(lambda s: bool(OBJECT_IN_HAND.search(s)))
    S["hand_scene"] = txt.map(lambda s: bool(HAND_SCENE.search(s)))
    S["body"] = txt.map(lambda s: bool(BODY.search(s)))
    cols = ["v1", "v2", "transform", "in_hand", "hand_scene", "body"]
    lines = ["# Expert statement patterns (train+val, counts only)", ""]
    for sub in ["P", "HN", "P_out", "U"]:
        s = S[S.subset == sub]
        if not len(s):
            continue
        vid = s.groupby("video_id")[cols].any()
        lines.append(f"## {sub}: {len(s)} statements, {len(vid)} videos")
        lines.append("| pattern | statements | % | videos | % |")
        lines.append("|---|---|---|---|---|")
        for c in cols:
            lines.append(f"| {c} | {int(s[c].sum())} | {100 * s[c].mean():.1f} | {int(vid[c].sum())} | {100 * vid[c].mean():.1f} |")
        both = (vid["v1"] | vid["v2"])
        tr_only = vid["transform"] & ~both
        both_hand = both & vid["hand_scene"]
        lines.append(f"| v1 or v2 | | | {int(both.sum())} | {100 * both.mean():.1f} |")
        lines.append(f"| transform & not (v1 or v2) | | | {int(tr_only.sum())} | {100 * tr_only.mean():.1f} |")
        lines.append(f"| (v1 or v2) & hand_scene | | | {int(both_hand.sum())} | {100 * both_hand.mean():.1f} |")
        lines.append("")
    # which subset do transformation statements land in?
    t = S[S["transform"]]
    lines.append("## transformation statements by subset")
    lines.append(t.subset.value_counts().to_string())
    out = Path(cfg["paths"]["work"]) / "results" / "statement_stats.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("wrote", out)


if __name__ == "__main__":
    main()
