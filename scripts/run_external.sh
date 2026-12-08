#!/usr/bin/env bash
# External judges (12/08 pre-registration §10.4), separate from the main chain: a failure here never stops it.
#   bash scripts/run_external.sh dev    # Friday: 20 val videos -> format check -> work/external/ready_<judge>
#   bash scripts/run_external.sh test   # Monday after the freeze: only judges that passed the Friday check
# Needs the judge env and checkpoints of docs/EXTERNAL_JUDGES.md. Variables: S (as always), VPHY_ENV (vphy),
# EXT (~/ghj/ext), GPU (1).
set -uo pipefail
cd "$(dirname "$0")/.."
STAGE="${1:-}"; [[ "$STAGE" == dev || "$STAGE" == test ]] || { echo "usage: run_external.sh dev|test"; exit 2; }
[[ "${S:-}" == --set* ]] || { echo "S is not set"; exit 2; }
ENV="${VPHY_ENV:-vphy}"; EXT="${EXT:-$HOME/ghj/ext}"; GPU="${GPU:-1}"
SPLIT=val; [[ "$STAGE" == test ]] && SPLIT=test
O="$PWD/work/external/$SPLIT"; R="$PWD/work/external"
RUN="conda run -n $ENV --no-capture-output"
if [[ "$STAGE" == dev ]]; then python scripts/28_external_judges.py $S make --split val --n 20
else python scripts/28_external_judges.py $S make --split test; fi || exit 1

judge() {   # judge <name> <command...>
  local j=$1; shift
  if [[ "$STAGE" == test && ! -f "$R/ready_$j" ]]; then echo "[skip] $j: did not pass the Friday check"; return; fi
  echo "[start $(date '+%m/%d %H:%M')] $j"
  if "$@" > "$O/$j.log" 2>&1; then echo "[ok $(date '+%m/%d %H:%M')] $j"
  else echo "[FAIL $(date '+%m/%d %H:%M')] $j — see $O/$j.log (reported as not run, pre-registration §10.4)"; fi
}
rm -f "$O/videocon_out.csv"
judge videocon bash -c "cd '$EXT/videophy/videocon/training/pipeline_video' && CUDA_VISIBLE_DEVICES=$GPU $RUN python entailment_inference.py --input_csv '$O/videocon_in.csv' --output_csv '$O/videocon_out.csv' --checkpoint '$EXT/ckpt/videocon_physics' --batch_size 2"
judge vp2_rule bash -c "CUDA_VISIBLE_DEVICES=$GPU $RUN python tools/videophy2_rule_raw.py --repo '$EXT/videophy' --checkpoint '$EXT/ckpt/videophy_2_auto' --task rule --input_csv '$O/vp2_rule_in.csv' --output_csv '$O/vp2_rule_out.csv'"
judge vp2_pc bash -c "CUDA_VISIBLE_DEVICES=$GPU $RUN python tools/videophy2_rule_raw.py --repo '$EXT/videophy' --checkpoint '$EXT/ckpt/videophy_2_auto' --task pc --input_csv '$O/vp2_pc_in.csv' --output_csv '$O/vp2_pc_out.csv'"
python scripts/28_external_judges.py $S score --split $SPLIT
