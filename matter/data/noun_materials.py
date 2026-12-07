"""Material of caption nouns outside the lexicon (v3.16). The CLIP crop fallback labelled sink, chicken, mushroom,
rim and handle as liquid (it sees the bounding box, liquid around the object included, and has no 'food' class), so
the material of such nouns is decided from the noun itself: the local LLM proposes a class for every noun, the team
reviews the table, and the reviewed table is frozen (docs/noun_materials.csv) and used at measurement time."""
from __future__ import annotations
from collections import Counter

CLASSES = ("liquid", "rigid", "soft", "food", "plume", "granular", "viscous", "part", "ambiguous")
# proposed mapping to the pipeline materials (reviewed with the table): solid food is audited like deformable
# objects (existence only), parts of objects / fixed surfaces and vague nouns are not audited as objects
TO_MATERIAL = {"liquid": "liquid", "rigid": "rigid", "soft": "deformable", "food": "deformable", "plume": "plume",
               "granular": "granular", "viscous": "viscoelastic", "part": "unknown", "ambiguous": "unknown"}

SYSTEM = (
    "You classify the physical material of an object named by an English noun, as it usually appears in everyday "
    "household or kitchen videos. Answer with exactly one word from this list:\n"
    "liquid - a pourable fluid (water, lemonade, stock)\n"
    "rigid - a hard object that keeps its shape (cup, stone, sink)\n"
    "soft - a soft solid that bends or folds (cloth, paper, sponge)\n"
    "food - a solid food item or dish (sandwich, steak, cookie)\n"
    "plume - smoke, steam or fire\n"
    "granular - powder, sand or grains\n"
    "viscous - a thick paste or semi-solid (ketchup, mayonnaise, paste)\n"
    "part - a part of an object or a fixed surface, not an object by itself (knob, edge, countertop)\n"
    "ambiguous - the noun does not name one material (blend, thing, contents)")


def messages(noun: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"Noun: {noun}\nAnswer:"}]


def parse(text: str) -> str:
    """First class word in the model's answer, else 'ambiguous'."""
    t = (text or "").strip().lower()
    for w in t.replace(",", " ").replace(".", " ").split():
        if w in CLASSES:
            return w
    return "ambiguous"


def unknown_nouns(captions, subsets, build) -> tuple[Counter, dict]:
    """Nouns that build_prompts sends to SAM with material 'unknown' (= decided by CLIP so far), counted per video,
    overall and per subset."""
    total, by_sub = Counter(), {}
    for cap, sub in zip(captions, subsets):
        p = build(cap or "")
        nouns = {o for o in p["objects"] if p["material"].get(o) == "unknown"}
        for n in nouns:
            total[n] += 1
            by_sub.setdefault(sub, Counter())[n] += 1
    return total, by_sub


# ---------------------------------------------------------------- measurement-time use (v3.16 M1, 12/07)
PIPELINE_MATERIALS = {"rigid", "liquid", "deformable", "plume", "granular", "viscoelastic", "unknown"}
_TABLES: dict = {}
NON_NOUN_PROMPTS = {"liquid"}          # added by build_prompts from pour words, not a caption noun


def load_table(path) -> dict:
    """Reviewed table docs/noun_materials.csv -> {noun: material}. Cached per path."""
    import csv
    from pathlib import Path
    p = Path(path)
    if not p.is_absolute():
        p = Path(__file__).resolve().parents[2] / p
    key = str(p)
    if key not in _TABLES:
        with open(p, encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        tab = {r["noun"].strip().lower(): r["material"].strip() for r in rows if r.get("noun")}
        bad = {m for m in tab.values() if m not in PIPELINE_MATERIALS}
        if bad:
            raise ValueError(f"{p}: unknown material values {sorted(bad)}")
        _TABLES[key] = tab
    return _TABLES[key]


def resolve_materials(stored: dict, prompts: list, lexicon: dict, table: dict) -> tuple[dict, dict]:
    """Material per prompt at measurement time.

    Lexicon nouns keep the lexicon; every other caption noun takes the reviewed table (missing -> unknown), so the
    CLIP crop decision stored at extraction is no longer used for material. Prompts that are not caption nouns
    (e.g. the generic 'liquid' prompt) keep the stored value. Returns (material, changes {prompt: (old, new)})."""
    out, changes = dict(stored), {}
    for p in prompts:
        if p in lexicon:
            new = lexicon[p]
        elif p in NON_NOUN_PROMPTS and p not in table:
            new = stored.get(p, "unknown")
        else:
            new = table.get(p.lower(), "unknown")
        if stored.get(p) != new:
            changes[p] = (stored.get(p), new)
        out[p] = new
    return out, changes
