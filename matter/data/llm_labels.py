"""Statement labels extracted by an open LLM from the experts' explanations (final label source, v3.14).

The explanation text is written by people (Physion-Eval experts). Deciding whether one statement describes a
*conservation* violation, which pattern and which material, is an extraction step done by a fixed prompt on a
local instruct model with greedy decoding (reproducible, no API). Keyword rules (labels.py) are kept as the
comparison and fallback. A small human check (scripts/02c_check_sheet.py, 40 statements) reports the
extraction accuracy. The explanation text is never given to any detector or classifier.
"""
from __future__ import annotations
import json
import re

SYSTEM = """You label one sentence from an expert's explanation of a physics glitch in an AI-generated video.
Decide whether the sentence describes a MATERIAL CONSERVATION violation: the AMOUNT of an object or substance
changes without a visible cause. Answer with one JSON object only.

Patterns (pick all that apply):
V1 = suddenly decreases or disappears; V2 = suddenly increases or appears out of nowhere;
V3 = gradually decreases without cause; V4 = gradually increases without cause;
V5 = decreases/disappears and then returns (flicker, reappears, restored);
V6 = an action that should change the amount (pouring, filling, draining) happens but the amount does not change.
Not conservation: motion without force, passing through objects, lighting/colour/shadow/reflection, shape change
or deformation without amount change, wrong speed, texture/blur, body parts (fingers merging, hands deforming),
expected changes that are missing (no ash, no splash, no scratch, ice not melting), physically caused changes
(cutting increases pieces, eating, melting, boiling, mixing) unless the amount itself is impossible.
Material of the object whose amount changes:
rigid (solid object: cup, ball, fork, food pieces, ice block), liquid (water, milk, juice, coffee, oil, soup, any
liquid in a container or puddle), deformable (cloth, paper, bread, sponge, bag), viscoelastic (dough, butter,
cream, foam, sauce, honey, toothpaste), granular (sand, powder, rice, flour, dust), plume (smoke, steam, fire,
cloud, mist), thin_film (thin water film, stain), body, unknown (not stated, e.g. "the object").
JSON keys: "conservation": "yes"|"no"|"unclear", "patterns": [..], "material": one of the materials, "object": short noun or ""."""

EXAMPLES = [
    ("at 2.2s the iron block in the character's left hand suddenly disappears",
     {"conservation": "yes", "patterns": ["V1"], "material": "rigid", "object": "iron block"}),
    ("liquid is continuously added to the cup throughout the video, but the amount of liquid in the cup does not increase",
     {"conservation": "yes", "patterns": ["V6"], "material": "liquid", "object": "liquid in cup"}),
    ("the ball moves up and down on its own without any external force",
     {"conservation": "no", "patterns": [], "material": "rigid", "object": "ball"}),
    ("between 0.1s and 0.3s the white item in the character's hand disappears into thin air and is replaced by an item wrapped in tin foil",
     {"conservation": "yes", "patterns": ["V1", "V2"], "material": "unknown", "object": "white item"}),
    ("at 3.3s the glove merges with the left thumb and the thumb is deformed",
     {"conservation": "no", "patterns": [], "material": "body", "object": "thumb"}),
    ("additional smoke suddenly appears in the upper right corner of the smoke area",
     {"conservation": "yes", "patterns": ["V2"], "material": "plume", "object": "smoke"}),
]
VALID_MAT = {"rigid", "liquid", "deformable", "viscoelastic", "granular", "plume", "thin_film", "body", "unknown"}


def messages(statement: str) -> list[dict]:
    m = [{"role": "system", "content": SYSTEM}]
    for s, y in EXAMPLES:
        m += [{"role": "user", "content": s}, {"role": "assistant", "content": json.dumps(y)}]
    m.append({"role": "user", "content": statement})
    return m


def parse(text: str) -> dict:
    """Robust JSON parse; anything unparsable becomes 'unclear' (excluded from P, counted in the report)."""
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        d = {}
    cons = str(d.get("conservation", "unclear")).lower()
    pats = [p for p in d.get("patterns", []) if p in ("V1", "V2", "V3", "V4", "V5", "V6")]
    mat = str(d.get("material", "unknown")).lower()
    mat = mat if mat in VALID_MAT else "unknown"
    return dict(llm_conservation=cons if cons in ("yes", "no", "unclear") else "unclear", llm_patterns=pats,
                llm_material=mat, llm_object=str(d.get("object", ""))[:40], llm_raw=(text or "")[:300])


def to_statement_table(S_llm):
    """Columns expected by labels.video_subsets: conservation (bool), material (scope materials), patterns."""
    S = S_llm.copy()
    S["conservation"] = (S["llm_conservation"] == "yes") & (S["llm_material"] != "body") & (S["llm_patterns"].map(len) > 0)
    S["material"] = S["llm_material"].replace({"body": "unknown"})
    S["patterns"] = S["llm_patterns"]
    return S


class LLMLabeler:
    """Greedy decoding with a local instruct model (default Qwen/Qwen3-8B, Apache-2.0)."""

    def __init__(self, repo: str = "Qwen/Qwen3-8B", batch_size: int = 32, max_new_tokens: int = 80):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(repo, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=torch.bfloat16, device_map="cuda").eval()
        self.bs, self.max_new = batch_size, max_new_tokens

    def _prompt(self, msgs):
        try:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def generate(self, list_of_messages: list[list[dict]]) -> list[str]:
        out = []
        for i in range(0, len(list_of_messages), self.bs):
            prompts = [self._prompt(m) for m in list_of_messages[i:i + self.bs]]
            x = self.tok(prompts, return_tensors="pt", padding=True).to("cuda")
            with self.torch.inference_mode():
                y = self.model.generate(**x, max_new_tokens=self.max_new, do_sample=False,
                                        pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
            out += self.tok.batch_decode(y[:, x["input_ids"].shape[1]:], skip_special_tokens=True)
        return out

    def label(self, statements: list[str]) -> list[dict]:
        return [parse(t) for t in self.generate([messages(s) for s in statements])]

    def translate_ko(self, statements: list[str]) -> list[str]:
        msgs = [[{"role": "system", "content": "Translate the user's sentence into natural Korean. Output only the translation."},
                 {"role": "user", "content": s}] for s in statements]
        return [t.strip() for t in self.generate(msgs)]
