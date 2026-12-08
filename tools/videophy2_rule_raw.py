"""VideoPhy-2 judge, rule / pc task, with the raw generated text saved (12/08 pre-registration §10.4).

Same model loading, prompt templates, 32-frame sampling and greedy decoding as the official
VIDEOPHY2/inference.py (MIT licence, github.com/Hritikbansal/videophy). The only change: the official script maps
any unparseable answer to 0 (= violation for the rule task); here the raw text and a parse flag are kept, so
violated / followed / indeterminate / parse failure are counted separately.

Run inside the separate judge environment (never the matter env), from anywhere:
  python tools/videophy2_rule_raw.py --repo ~/ghj/ext/videophy --checkpoint ~/ghj/ext/ckpt/videophy_2_auto \
      --task rule --input_csv IN.csv --output_csv OUT.csv
"""
import argparse
import re
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True, help="clone of github.com/Hritikbansal/videophy")
ap.add_argument("--checkpoint", required=True)
ap.add_argument("--task", choices=["rule", "pc"], default="rule")
ap.add_argument("--input_csv", required=True)
ap.add_argument("--output_csv", required=True)
ap.add_argument("--num_frames", type=int, default=32)
args = ap.parse_args()
sys.path.insert(0, str(Path(args.repo).expanduser() / "VIDEOPHY2"))

import pandas as pd                                                       # noqa: E402
import torch                                                              # noqa: E402
from tqdm import tqdm                                                     # noqa: E402
from transformers.models.llama.tokenization_llama import LlamaTokenizer   # noqa: E402
from mplug_owl_video.modeling_mplug_owl import MplugOwlForConditionalGeneration          # noqa: E402
from mplug_owl_video.processing_mplug_owl import MplugOwlImageProcessor, MplugOwlProcessor  # noqa: E402
from template import PROMPT_RULE, PROMPT_PHYSICS                          # noqa: E402

GEN = dict(do_sample=False, top_k=1, temperature=0.001, max_length=256)  # as in the official script
NUM = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "0": 0, "1": 1, "2": 2, "3": 3, "4": 4, "5": 5}


def parse(text: str):
    """Official parsing order (first key found as a substring); None instead of the official fallback 0."""
    t = text.lower().strip()
    for k, v in NUM.items():
        if k in t:
            return v
    d = re.findall(r"\d", t)
    return int(d[0]) if d and int(d[0]) in NUM.values() else None


def main():
    ck = str(Path(args.checkpoint).expanduser())
    tok = LlamaTokenizer.from_pretrained(ck)
    proc = MplugOwlProcessor(MplugOwlImageProcessor.from_pretrained(ck), tok)
    model = MplugOwlForConditionalGeneration.from_pretrained(ck, torch_dtype=torch.bfloat16, device_map={"": "cpu"})
    model = model.eval().to("cuda").to(torch.bfloat16)
    df = pd.read_csv(args.input_csv)
    raws, labels, oks = [], [], []
    with torch.no_grad():
        for _, row in tqdm(df.iterrows(), total=len(df)):
            prompt = PROMPT_RULE.format(rule=row["rule"]) if args.task == "rule" else PROMPT_PHYSICS
            try:
                x = proc(text=[prompt], videos=[row["videopath"]], num_frames=args.num_frames, return_tensors="pt")
                x = {k: (v.bfloat16() if v.dtype == torch.float else v).to(model.device) for k, v in x.items()}
                out = tok.decode(model.generate(**x, **GEN).tolist()[0], skip_special_tokens=True)
            except Exception as e:                                        # unreadable video etc.
                out = f"<error: {type(e).__name__}: {e}>"
            lab = parse(out) if not out.startswith("<error") else None
            raws.append(out); labels.append(lab); oks.append(lab is not None)
    df["raw"], df["label"], df["parse_ok"] = raws, labels, oks
    df.to_csv(args.output_csv, index=False)
    print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    print(f"{len(df)} rows, parse failures {int((~df.parse_ok).sum())} -> {args.output_csv}")


if __name__ == "__main__":
    main()
