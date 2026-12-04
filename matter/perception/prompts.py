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
}
# actors/tools used as interaction evidence (not audited objects)
TOOLS = {"hand": "hand", "knife": "knife", "sponge": "sponge", "cloth": "cloth", "rag": "rag", "towel": "towel"}
STREAM_PROMPT = "stream of liquid"
# rigid objects that can hold liquid (pour source / sink candidates) and fixed liquid sources
CONTAINERS = {"cup", "mug", "glass", "bowl", "pan", "pot", "bottle", "can", "jar", "kettle", "container", "funnel",
              "pitcher", "teapot", "measuring cup", "vase", "basin", "sink", "bucket", "tray"}
TAPS = {"faucet", "tap", "dripper", "spout"}
NOUN2MAT = {n: m for m, ns in LEXICON.items() for n in ns}
_WORD = {n: re.compile(r"\b" + re.escape(n) + r"(e?s)?\b", re.I) for n in NOUN2MAT}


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
    cap = (caption or "").lower()
    extra = ["hand"]
    if any(w in cap for w in ("pour", "drip", "fill", "tap", "faucet")):
        extra.append(STREAM_PROMPT)
        if any(w in cap for w in ("tap", "faucet")) and not any(t in objs for t in TAPS):
            extra.append("faucet")
    if any(w in cap for w in ("cut", "slice", "chop", "dice")) and "knife" not in objs:
        extra.append("knife")
    if any(w in cap for w in ("wipe", "clean", "mop", "scrub")):
        extra += [t for t in ("sponge", "cloth") if t not in objs]
    return dict(objects=objs, extra=extra, material={o: NOUN2MAT[o] for o in objs})
