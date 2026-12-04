"""Subset labels P / HN / CN / U / P-out from expert explanations (keyword rules, plan §3).

These rule labels are *drafts*. The final labels are the rule labels with human-reviewed
overrides applied (`apply_review`). Expert explanations are used only to build labels and are
never given to any model as input.
"""
from __future__ import annotations
import re
from collections import defaultdict

import pandas as pd

R = lambda p: re.compile(p, re.I)

# --- statement splitting -----------------------------------------------------------------------
_SPLIT = re.compile(r";|\.\s+(?=[A-Z0-9(])|\n|(?<=\))\s+(?=[A-Z])|,\s*(?=(?:at\s+)?\d+(?:\.\d+)?\s*s\b)|,\s*(?=from\s+\d)")


def split_statements(text: str) -> list[str]:
    parts = _SPLIT.split(text or "")
    return [p.strip(" ()[]\"'") for p in parts if p and len(p.strip()) > 12]


# --- pattern keywords (V1–V5, count, level) and V6 -----------------------------------------------
PATTERNS = {
    "V1": R(r"\b(disappear\w*|vanish\w*|gone|disintegrat\w*|cease(s|d)? to exist|no longer (visible|there|present)|into thin air)\b"),
    "V2": R(r"\b(appear(s|ed|ing)? (suddenly|out of|from nowhere|abruptly|without)|suddenly appear\w*|out of (thin air|nowhere)|materializ\w*|pops? up|emerg\w* (from nowhere|suddenly|out of)|spontaneous\w* (appear|form|generat)\w*)\b"),
    "V3": R(r"\b(gradually (shrink|decreas|diminish|disappear|fade|reduc|get(s|ting)? smaller)\w*|(keeps?|continu\w*) (to )?(shrink|decreas|diminish|reduc)\w*|shrink\w*|shrank|(becom|get)\w* (smaller|thinner|less)|decreas\w* (in size|in amount|in volume|without)|less and less|smaller and smaller)\b"),
    "V4": R(r"\b(gradually (grow|increas|expand|get(s|ting)? (bigger|larger))\w*|(keeps?|continu\w*) (to )?(grow|increas|expand|ris|accumulat)\w*|grow\w* (larger|bigger)|(becom|get)\w* (larger|bigger|more)|increas\w* (in size|in amount|in volume|without)|swell\w*|more and more|bigger and bigger|accumulat\w*)\b"),
    "V5": R(r"\b(reappear\w*|re-appear\w*|restor\w*|revert\w*|return(s|ed)? to (its|the) (original|previous)|back to (its|the) original|reassembl\w*|regrow\w*|becomes? whole again|refill\w*|recover\w*)\b"),
    "CNT": R(r"\b(number of [\w\s-]{1,25}?(suddenly )?(increas|decreas|chang|doubl|multipl)\w*|(more|fewer|extra|additional) [\w-]+ (suddenly )?(appear|emerg)\w*|duplicat\w*|multipl(y|ies|ied)|clon\w*|split(s|ting)? into (two|three|several)|becomes? (two|three|several))\b"),
    "LV": R(r"\b(amount of [\w\s-]{1,20}?(is |does )?(not|n't) (increas|decreas|chang|reduc)\w*|water level|liquid level|level of (the )?(water|liquid|milk|coffee|tea|juice|oil|soup)|fill(s|ed|ing)? up|does(n'?t| not) (fill|rise|increase|decrease|drop|empty|reduce|change)|amount of (water|liquid|milk|juice|coffee|tea|oil|sauce|soup|food)|overflow\w*|volume)\b"),
}
V6 = R(r"((does not|doesn't|did not|didn't|not|no|never|without)\s+(\w+\s+){0,3}(ris\w+|increas\w+|chang\w+|go(es)? up|fill\w*|decreas\w+|drop\w*|reduc\w+|empt\w+)|remain\w*\s+(the same|unchanged|constant)|stays? (the same|unchanged|constant))")
V6_AMOUNT = R(r"\b(level|amount|volume|water|liquid|milk|juice|coffee|tea|oil|content)\b")
V6_CAUSE = R(r"\b(pour\w*|pours?|flow\w*|fill\w*|tap|faucet|drink\w*|drain\w*|added|adding|spill\w*|inject\w*)\b")
BODY = R(r"\b(finger\w*|thumb\w*|hands?|palms?|wrists?|arms?|legs?|feet|foot|face\w*|eyes?|mouth|teeth|body|limbs?|nails?|knuckles?|hair|person|man|woman|character)\b")
OBJECT_IN_HAND = R(r"\b(in (the |his |her |their |the character's )?(left |right )?hand|holding|held)\b")

# material lexicon (order matters: first match wins)
MATERIALS = [
    ("granular", R(r"\b(sand|rice|flour|sugar|salt|grains?|crumbs?|powder\w*|beans?|seeds?|cereal|spices?|pepper|coffee grounds|oats|lentils|soil|dirt|gravel|sesame|dust)\b")),
    ("viscoelastic", R(r"\b(dough|slime|gel|jelly|cream|butter|batter|honey|syrup|foam|paste|mud|yogh?urt|sauce|ketchup|mayonnaise|melted cheese|toothpaste|glue|lotion|suds|bubbles?)\b")),
    ("plume", R(r"\b(steam|smoke|vapou?r|mist|fog|flames?|fire|gas|clouds?)\b")),
    ("thin_film", R(r"\b(stains?|film|wet (spot|mark)|moisture|condensation)\b")),
    ("liquid", R(r"\b(water|liquid|milk|juice|coffee|tea|oil|wine|beer|soda|broth|soup|drinks?|beverage|droplets?|drops? of|puddle|stream)\b")),
    ("deformable", R(r"\b(cloth|towel|paper|sponge|rag|bread|bag|tissue|napkin|clothes|shirt|blanket|rope|string|wire|plastic wrap|foil|noodles?|meat|cheese|leaf|leaves|lettuce|rubber|glove|tape)\b")),
    ("rigid", R(r"\b(cup|mug|glass|plate|bowl|pan|pot|lid|knife|fork|spoon|spatula|bottle|can|jar|box|tray|board|ball|block|stone|rock|phone|remote|kettle|tap|faucet|car|vehicle|wheel|chair|table|door|drawer|book|key|coin|toy|apple|orange|lemon|potato|onion|egg|tomato|carrot|banana|fruit|vegetable|broccoli|garlic|tool|container|shelf|cabinet|sink|stove|ice|cube|sphere|marble|pencil|pen|straw|plank|brick|bolt|nut|screw|domino|card|lighter|chunks?|slices?|pieces?)s?\b")),
]
CORE = {"rigid", "liquid"}
LIMITED = {"deformable"}


def material_of(text: str) -> str:
    return next((m for m, p in MATERIALS if p.search(text)), "unknown")


def statement_rules(stmt: str) -> dict:
    pats = [k for k, p in PATTERNS.items() if p.search(stmt)]
    body = bool(BODY.search(stmt)) and not OBJECT_IN_HAND.search(stmt)
    v6 = bool(V6.search(stmt) and V6_AMOUNT.search(stmt) and V6_CAUSE.search(stmt))
    if v6 and "V6" not in pats:
        pats.append("V6")
    return dict(patterns=pats, body=body, material=material_of(stmt),
                conservation=bool(pats) and not body)


def rule_labels(meta: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (statements, videos) with draft subset per video.

    subset: P (core material conservation), P_out (conservation, other materials only),
            HN (other violations), CN (no violation), U (no explanation / contradictory label)
    """
    stmts = []
    for r in meta.itertuples():
        if r.has_glitches != 1:
            continue
        if "no explanation provided" in (r.reasoning or "").lower():
            continue
        for i, s in enumerate(split_statements(r.reasoning)):
            d = statement_rules(s)
            stmts.append(dict(video_id=r.video_id, k=i, statement=s, **d,
                              patterns_str="|".join(d["patterns"])))
    S = pd.DataFrame(stmts)
    by_vid = defaultdict(set)
    pats = defaultdict(set)
    for r in S.itertuples():
        if r.conservation:
            by_vid[r.video_id].add(r.material)
            pats[r.video_id].update(r.patterns)
    return S, video_subsets(meta, S, suffix="rule")


def video_subsets(meta: pd.DataFrame, S: pd.DataFrame, suffix: str = "rule") -> pd.DataFrame:
    """Statement labels (conservation, material, patterns) -> video subsets P / P_unk / P_out / HN / CN / U."""
    by_vid = defaultdict(set)
    pats = defaultdict(set)
    for r in S.itertuples():
        if r.conservation:
            by_vid[r.video_id].add(r.material)
            pats[r.video_id].update(r.patterns)
    explained = set(S["video_id"]) if len(S) else set()

    def subset(r) -> str:
        if r.has_glitches == 0:
            return "CN"
        if r.glitch_category == "No Issue" or r.video_id not in explained:
            return "U"
        mats = by_vid.get(r.video_id)
        if not mats:
            return "HN"
        if mats & CORE:
            return "P"
        if "unknown" in mats:
            return "P_unk"          # conservation statement without a material word -> resolved from video
        return "P_out"

    V = meta[["video_id", "filename", "scene", "model", "view", "has_glitches",
              "glitch_category", "severity"]].copy()
    V[f"subset_{suffix}"] = [subset(r) for r in meta.itertuples()]
    V[f"materials_{suffix}"] = V["video_id"].map(lambda v: "|".join(sorted(by_vid.get(v, []))))
    V[f"patterns_{suffix}"] = V["video_id"].map(lambda v: "|".join(sorted(pats.get(v, []))))
    return V



def apply_review(V: pd.DataFrame, review: pd.DataFrame | None) -> pd.DataFrame:
    """Human-reviewed final labels override rule labels.

    `review` needs columns video_id and final_subset (P/P_unk/HN/CN/U/P_out); other columns ignored.
    """
    V = V.copy()
    src = "llm" if "subset_llm" in V else "rule"
    V["subset"] = V[f"subset_{src}"]
    V["label_source"] = src
    if review is not None and len(review):
        m = review.dropna(subset=["final_subset"]).set_index("video_id")["final_subset"]
        hit = V["video_id"].isin(m.index)
        V.loc[hit, "subset"] = V.loc[hit, "video_id"].map(m)
        V.loc[hit, "label_source"] = "human"
    return V


def reassign_p_unknown(V: pd.DataFrame, video_materials: dict) -> pd.DataFrame:
    """P-미상 -> P or P-밖 from the materials seen in the video (caption lexicon + CLIP on tracked objects),
    never from detector outputs (no circularity, plan §3). video_materials: video_id -> set of materials of
    audited objects. In-scope material present and no out-of-scope-only evidence -> P; only out-of-scope
    materials -> P_out; nothing usable -> stays P_unk (excluded, reported)."""
    V = V.copy()
    out_scope = {"plume", "granular", "viscoelastic", "thin_film"}
    for i, r in V[V["subset"] == "P_unk"].iterrows():
        mats = set(video_materials.get(r["video_id"], set())) - {"unknown"}
        if mats & CORE:
            V.at[i, "subset"] = "P"
            V.at[i, "label_source"] = "video_material"
        elif mats and mats <= (out_scope | {"deformable"}):
            V.at[i, "subset"] = "P_out"
            V.at[i, "label_source"] = "video_material"
    return V
