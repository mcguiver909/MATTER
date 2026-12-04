#!/usr/bin/env bash
# Download every frozen model once into the Hugging Face cache (weights are never committed to git).
# SAM 3.1 is gated: request access on its model page, then `hf auth login` before running this.
set -euo pipefail
for repo in facebook/sam3.1 Ruicheng/moge-3-vitl facebook/dinov2-small openai/clip-vit-base-patch32 MCG-NJU/videomae-base Qwen/Qwen3-8B; do
  echo "== $repo"
  hf download "$repo" >/dev/null
done
python - <<'PY'
from torchvision.models.optical_flow import raft_large, Raft_Large_Weights
raft_large(weights=Raft_Large_Weights.DEFAULT)   # torchvision caches RAFT weights under ~/.cache/torch
print("RAFT ok")
PY
python -m spacy download en_core_web_sm || echo "spaCy model optional (caption nouns outside the lexicon)"
echo "all models cached"
