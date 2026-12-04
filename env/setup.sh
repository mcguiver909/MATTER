#!/usr/bin/env bash
# One pinned environment for SAM 3.1 + MoGe-3 + RAFT + VideoMAE on Linux / WSL2 (CUDA 12.8 wheels).
# MoGe-3 needs FlexGEMM/Triton, which has no native-Windows or macOS wheels: use Linux or WSL2.
set -euo pipefail
ENV=${1:-matter}
conda create -y -n "$ENV" python=3.12
eval "$(conda shell.bash hook)"
conda activate "$ENV"
pip install torch==2.10.0 torchvision --index-url https://download.pytorch.org/whl/cu128
# SAM 3 / 3.1 (official repo, pinned commit). FlashAttention-3 is NOT installed: it targets Hopper GPUs;
# configs/default.yaml keeps sam3.use_fa3=false for RTX 3090 / Ampere.
pip install "git+https://github.com/facebookresearch/sam3.git@31cb7e624e4fe95301b1be1d4e809111593d2e45"
# MoGe-3 (pinned commit). Install with --no-deps semantics for torch so the cu128 build above is kept.
pip install "git+https://github.com/microsoft/MoGe.git@74fbce054ebed49800de42d0ad0e83495065719a"
python - <<'PY'
import torch; assert torch.version.cuda.startswith("12.8"), f"torch was replaced: {torch.__version__}"
print("torch", torch.__version__, "cuda", torch.version.cuda)
PY
pip install -r "$(dirname "$0")/../requirements.txt"
echo "done. next: hf auth login  (SAM 3.1 is gated)  ->  bash scripts/download_models.sh"
