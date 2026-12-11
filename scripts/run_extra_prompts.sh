#!/usr/bin/env bash
# 12/11 (prereg §22): add generic prompts to the existing raw perception, SAM only (MoGe / RAFT reused).
# Reads work/raw/<id>.pkl.gz, writes work/raw_x/<id>.pkl.gz; work/raw is never modified. One shard per GPU.
#   export S="--set ..."       # the usual S
#   bash scripts/run_extra_prompts.sh            # 4 GPUs, P/HN/CN (train/val/test), ~16 h
#   tail -f work/logs/extra_*.log
set -uo pipefail
cd "$(dirname "$0")/.."
[[ "${S:-}" == --set* ]] || { echo "S is not set"; exit 2; }
PROMPTS="${PROMPTS:-object,utensil,tool,item,cloth}"
GPUS="${GPUS:-0 1 2 3}"
N=$(echo $GPUS | wc -w)
mkdir -p work/logs work/raw_x
i=0
for g in $GPUS; do
  CUDA_VISIBLE_DEVICES=$g nohup python scripts/04_extract.py $S --subsets P,HN,CN --shard $i --nshards $N \
      --extra-prompts "$PROMPTS" --merge-raw raw --raw-out raw_x > work/logs/extra_$i.log 2>&1 &
  echo "shard $i on GPU $g (pid $!)"
  i=$((i+1))
done
echo "prompts: $PROMPTS | progress: tail -f work/logs/extra_*.log | done files: ls work/raw_x | wc -l"
