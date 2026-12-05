"""Text prompts for SAM 3.1 and the object -> material map, derived from the video caption only.

SAM 3 concept prompts must be short noun phrases. Material comes from a noun lexicon
(CLIP is a fallback for nouns outside it, see material.py).
"""
from __future__ import annotations
import re

LEXICON = {
    "rigid": ["cup", "mug", "glass", "plate", "bowl", "pan", "pot", "lid", "knife", "fork", "spoon",
              "spatula", "bottle", "can", "jar", "box", "tray", "cutting board", "ball", "block", "stone",
              "phone", "kettle", "faucet", "car", "wheel", "chair", "book", "key", "coin", "toy", "apple",
              "orange", "lemon", "potato", "onion", "egg", "tomato", "carrot", "banana", "broccoli",
              "garlic", "container", "ice cube", "sphere", "marble", "pencil", "pen", "brick", "lighter",
              "dripper", "funnel", "pitcher", "teapot", "measuring cup", "vase"],
    "liquid": ["water", "milk", "juice", "coffee", "tea", "oil", "wine", "beer", "soda", "soup", "broth", "liquid"],
    "deformable": ["towel", "cloth", "paper", "sponge", "rag", "bread", "bag", "tissue", "napkin", "plastic wrap",
                   "foil", "noodles", "meat", "cheese", "leaf", "lettuce", "glove", "tape"],
    # out of scope (tracked so that R-agn sees them; R-mat / R-full exempt them, plan §4.1 scope table)
    "plume": ["smoke", "steam", "vapor", "mist", "fog", "flame", "fire"],
    "granular": ["sand", "rice", "flour", "sugar", "salt", "powder", "dust", "soil"],
    "viscoelastic": ["slime", "dough", "gel", "honey", "sauce", "foam", "butter", "cream", "toothpaste", "jelly"],
    "thin_film": ["water film", "stain", "puddle film"],
}
IN_SCOPE = {"rigid", "liquid", "deformable"}
# actors/tools used as interaction evidence (not audited objects)
TOOLS = {"hand": "hand", "knife": "knife", "sponge": "sponge", "cloth": "cloth", "rag": "rag", "towel": "towel"}
STREAM_PROMPT = "stream of liquid"
# rigid objects that can hold liquid (pour source / sink candidates) and fixed liquid sources
CONTAINERS = {"cup", "mug", "glass", "bowl", "pan", "pot", "bottle", "can", "jar", "kettle", "container", "funnel",
              "pitcher", "teapot", "measuring cup", "vase", "basin", "sink", "bucket", "tray"}
TAPS = {"faucet", "tap", "dripper", "spout"}
# collective / vague nouns: one SAM track would cover several objects (pilot: 'collection' of steel balls) or
# split one object into many pieces ('item', 'pair'), so they are not audited as single objects (fix F6)
GENERIC = {"collection", "pair", "item", "items", "set", "group", "thing", "things", "object", "objects", "stuff",
           "bunch", "piece", "pieces", "array", "series", "variety", "assortment", "number", "lot"}
NOUN2MAT = {n: m for m, ns in LEXICON.items() for n in ns}
_WORD = {n: re.compile(r"\b" + re.escape(n) + r"(e?s)?\b", re.I) for n in NOUN2MAT}


def other_nouns(caption: str, known: list[str], max_n: int = 2) -> list[str]:
    """Nouns outside the lexicon (material decided later by CLIP on the tracked crop, plan §4.1).
    Uses spaCy noun chunks when available, otherwise nothing (lexicon only)."""
    try:
        import spacy
        nlp = other_nouns.__dict__.setdefault("nlp", spacy.load("en_core_web_sm", disable=["ner"]))
    except Exception:  # noqa: BLE001
        return []
    skip = {"person", "individual", "hand", "hands", "perspective", "view", "camera", "frame", "video", "scene",
            "table", "counter", "background", "surface", "kitchen", "room", "side", "top", "bottom", "left", "right"}
    out = []
    for ch in nlp(caption or "").noun_chunks:
        head = ch.root.lemma_.lower()
        if head in skip or head in GENERIC or head in NOUN2MAT or any(head in k for k in known) or head in out:
            continue
        out.append(head)
    return out[:max_n]


def caption_nouns(caption: str, max_prompts: int = 6) -> list[str]:
    """Nouns from the lexicon that appear in the caption, longest match first, de-duplicated."""
    found = []
    for n in sorted(NOUN2MAT, key=len, reverse=True):
        if _WORD[n].search(caption or "") and not any(n in f for f in found):
            found.append(n)
    # keep caption order
    found.sort(key=lambda n: _WORD[n].search(caption).start())
    return found[:max_prompts]


def build_prompts(caption: str, max_prompts: int = 6) -> dict:
    """Prompts to send to SAM 3.1: audited objects, plus tool/stream prompts for interaction evidence."""
    objs = caption_nouns(caption, max_prompts)
    unknown = other_nouns(caption, objs, max(0, max_prompts - len(objs)))
    cap = (caption or "").lower()
    extra = ["hand"]
    if any(w in cap for w in ("pour", "fill", "spill", "drip", "liquid")) and not any(NOUN2MAT[o] == "liquid" for o in objs):
        extra.append("liquid")
    if any(w in cap for w in ("pour", "drip", "fill", "tap", "faucet")):
        extra.append(STREAM_PROMPT)
        if any(w in cap for w in ("tap", "faucet")) and not any(t in objs for t in TAPS):
            extra.append("faucet")
    if any(w in cap for w in ("cut", "slice", "chop", "dice")) and "knife" not in objs:
        extra.append("knife")
    if any(w in cap for w in ("wipe", "clean", "mop", "scrub")):
        extra += [t for t in ("sponge", "cloth") if t not in objs]
    material = {o: NOUN2MAT[o] for o in objs}
    material.update({o: "unknown" for o in unknown})        # resolved by CLIP after tracking
    if "liquid" in extra:
        material["liquid"] = "liquid"
    return dict(objects=objs + unknown, extra=extra, material=material)
