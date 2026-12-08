#!/usr/bin/env bash
# Liquid v2 (prereg §14, 12/08): volume fraction + within-video tolerance + caption-gated V6, run in a separate
# work folder (work_v2) so that work/ (v1) is never touched. Resumable like run_chain.sh: each finished step
# leaves work_v2/chain/<step>.done and is skipped next time.
#
#   export S="--set paths.videos=... paths.metadata=..."      # the same S as always (must start with --set)
#   tmux new -s v2   # then inside:
#   mkdir -p work_v2
#   bash scripts/run_v2.sh val  2>&1 | tee -a work_v2/chain.log    # now: remeasure ... 26 val + adoption check
#   bash scripts/run_v2.sh test 2>&1 | tee -a work_v2/chain.log    # after the v1 Monday chain (12/14): test once
#
# Needs the v1 chain's outputs (read only): work/raw, work/videos.pkl, work/statements*.pkl,
# work/features/videomae_*.npz, work/measure_choice.txt, work/results/registered_auroc_val_cf.csv.
set -uo pipefail
cd "$(dirname "$0")/.."
STAGE="${1:-}"
[[ "$STAGE" == "val" || "$STAGE" == "test" ]] || { echo "usage: bash scripts/run_v2.sh val|test"; exit 2; }
[[ "${S:-}" == --set* ]] || { echo "S is not set (export S=\"--set paths.videos=... paths.metadata=...\")"; exit 2; }
V1=work; W=work_v2; D=$W/chain
WORKERS="${WORKERS:-16}"
need() { for f in "$@"; do [[ -e "$f" ]] || { echo "[FAIL] missing $f"; exit 1; }; done; }
need $V1/raw $V1/videos.pkl $V1/measure_choice.txt $V1/features/videomae_e3_cf.npz
mkdir -p "$D" $W/features
# v1 measurement choice (M1/M4 ...) + the three v2 switches; every step gets the same tokens
V2="$(cat $V1/measure_choice.txt) paths.work=./$W measure.level_proxy=volume engine.liquid_tolerance=self"

step() {      # step <name> <command...>
  local name=$1; shift
  if [[ -f "$D/$name.done" ]]; then echo "[skip] $name (done $(cat "$D/$name.done"))"; return 0; fi
  echo "[start $(date '+%m/%d %H:%M')] $name: $*"
  if "$@"; then date '+%m/%d %H:%M' > "$D/$name.done"; echo "[ok $(date '+%m/%d %H:%M')] $name"
  else echo "[FAIL $(date '+%m/%d %H:%M')] $name — fix, then run the same command again (finished steps are skipped)"; exit 1; fi
}

setup_v2() {  # read-only links to v1 inputs; videos.pkl is copied because 05b rewrites it
  local R; R=$(cd $V1 && pwd)
  [[ -e $W/raw ]] || ln -s "$R/raw" $W/raw
  for f in statements.pkl statements_llm.pkl; do [[ -e $V1/$f && ! -e $W/$f ]] && ln -s "$R/$f" $W/$f; done
  for f in $V1/features/videomae_*.npz; do [[ -e $W/features/$(basename "$f") ]] || ln -s "$R/features/$(basename "$f")" $W/features/; done
  [[ -e $W/videos.pkl ]] || cp $V1/videos.pkl $W/videos.pkl
  ls -l $W $W/features
}

if [[ "$STAGE" == "val" ]]; then
  step tests      python -m pytest -q tests
  step setup      setup_v2
  step remeasure  python scripts/05_remeasure.py $S $V2 --out series --workers "$WORKERS" --skip-existing \
                    --note "12/08 liquid v2 (prereg §14)"
  step resolve    python scripts/05b_resolve_p_unknown.py $S $V2 --redo
  step calib      python scripts/06_calibrate.py $S $V2 --secondary
  step thetadiag  python scripts/25_theta_diag.py $S $V2
  step rules      python scripts/07_run_rules.py $S $V2
  step features   python scripts/08_build_features.py $S $V2 --caption
  step fusion_e3  bash -c "python scripts/10_train_fusion.py $S $V2 --task e3 --vfeat-tag cf && python scripts/10b_late_fusion.py $S $V2 --task e3 --vfeat-tag cf"
  if [[ -e $W/features/videomae_e4_cf.npz ]]; then
    step fusion_e4 python scripts/10_train_fusion.py $S $V2 --task e4 --vfeat-tag cf
  fi
  step registered_val python scripts/26_registered_analyses.py $S $V2 --split val --fusion-tag cf
  step adopt_v2   python scripts/32_adopt_v2.py $S $V2
  echo "== v2 val finished $(date '+%m/%d %H:%M'). Decision: work_v2/results/v2_adoption.csv"
fi

if [[ "$STAGE" == "test" ]]; then             # prereg §14: v1 and v2 are both evaluated once on test
  need $D/adopt_v2.done $V1/results/gt_events_test.csv
  [[ -e $W/results/gt_events_test.csv ]] || cp $V1/results/gt_events_test.csv $W/results/
  step freeze     python scripts/26_registered_analyses.py $S $V2 --freeze 1214 --fusion-tag cf
  step test_once  python scripts/11_evaluate.py $S $V2 --fusion-tag cf --gt-events $W/results/gt_events_test.csv --require-e5
  step registered_test python scripts/26_registered_analyses.py $S $V2 --split test --fusion-tag cf
  echo "== v2 test finished $(date '+%m/%d %H:%M'): work_v2/results/test_report_cf.json, registered_*_test_cf.csv"
fi
