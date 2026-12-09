#!/usr/bin/env bash
# v1b (prereg §17, 12/09): v1 with the corrected existence check (per-candidate crop check, minimum run and check
# window), in a separate work folder (work_v1b) so that work/ (v1) is never touched; adds the rule R-exist
# (R-full's V1/V2 events only). Resumable like run_chain.sh: finished steps leave work_v1b/chain/<step>.done.
#
#   export S="--set paths.videos=... paths.metadata=..."      # the same S as always (must start with --set)
#   (no tmux on the server: nohup, as for run_v2.sh)
#   mkdir -p work_v1b
#   nohup bash scripts/run_v1b.sh val  >> work_v1b/chain.log 2>&1 &   # now: remeasure ... val table + adoption
#   nohup bash scripts/run_v1b.sh test >> work_v1b/chain.log 2>&1 &   # after the v1 Monday chain (12/14): test once
#
# Needs the v1 chain's outputs (read only): work/raw, work/videos.pkl, work/statements*.pkl,
# work/features/videomae_*.npz, work/measure_choice.txt, work/results/registered_auroc_val_cf.csv.
set -uo pipefail
cd "$(dirname "$0")/.."
STAGE="${1:-}"
[[ "$STAGE" == "val" || "$STAGE" == "test" ]] || { echo "usage: bash scripts/run_v1b.sh val|test"; exit 2; }
[[ "${S:-}" == --set* ]] || { echo "S is not set (export S=\"--set paths.videos=... paths.metadata=...\")"; exit 2; }
V1=work; W=work_v1b; D=$W/chain
WORKERS="${WORKERS:-16}"
need() { for f in "$@"; do [[ -e "$f" ]] || { echo "[FAIL] missing $f"; exit 1; }; done; }
need $V1/raw $V1/videos.pkl $V1/measure_choice.txt $V1/features/videomae_e3_cf.npz
mkdir -p "$D" $W/features
# v1 measurement choice (M1/M4 ...) + the v1b switch; every step gets the same tokens
TOK="$(cat $V1/measure_choice.txt) paths.work=./$W measure.existence_check=v1b"

step() {      # step <name> <command...>
  local name=$1; shift
  if [[ -f "$D/$name.done" ]]; then echo "[skip] $name (done $(cat "$D/$name.done"))"; return 0; fi
  echo "[start $(date '+%m/%d %H:%M')] $name: $*"
  if "$@"; then date '+%m/%d %H:%M' > "$D/$name.done"; echo "[ok $(date '+%m/%d %H:%M')] $name"
  else echo "[FAIL $(date '+%m/%d %H:%M')] $name — fix, then run the same command again (finished steps are skipped)"; exit 1; fi
}

setup_v1b() {  # read-only links to v1 inputs; videos.pkl is copied because 05b rewrites it
  local R; R=$(cd $V1 && pwd)
  [[ -e $W/raw ]] || ln -s "$R/raw" $W/raw
  for f in statements.pkl statements_llm.pkl; do [[ -e $V1/$f && ! -e $W/$f ]] && ln -s "$R/$f" $W/$f; done
  for f in $V1/features/videomae_*.npz; do [[ -e $W/features/$(basename "$f") ]] || ln -s "$R/features/$(basename "$f")" $W/features/; done
  [[ -e $W/videos.pkl ]] || cp $V1/videos.pkl $W/videos.pkl
  ls -l $W $W/features
}

if [[ "$STAGE" == "val" ]]; then
  step tests      python -m pytest -q tests
  step setup      setup_v1b
  step remeasure  python scripts/05_remeasure.py $S $TOK --out series --workers "$WORKERS" --skip-existing \
                    --note "12/09 v1b existence check (prereg §17)"
  step resolve    python scripts/05b_resolve_p_unknown.py $S $TOK --redo
  step calib      python scripts/06_calibrate.py $S $TOK --secondary
  step thetadiag  python scripts/25_theta_diag.py $S $TOK
  step rules      python scripts/07_run_rules.py $S $TOK
  step features   python scripts/08_build_features.py $S $TOK --caption
  step fusion_e3  bash -c "python scripts/10_train_fusion.py $S $TOK --task e3 --vfeat-tag cf && python scripts/10b_late_fusion.py $S $TOK --task e3 --vfeat-tag cf"
  if [[ -e $W/features/videomae_e4_cf.npz ]]; then
    step fusion_e4 python scripts/10_train_fusion.py $S $TOK --task e4 --vfeat-tag cf
  fi
  step registered_val python scripts/26_registered_analyses.py $S $TOK --split val --fusion-tag cf
  step final_val  python scripts/36_final_table.py $S --v1 work --v1b work_v1b
  echo "== v1b val finished $(date '+%m/%d %H:%M'). Decision: work_v1b/results/final_adoption.csv"
fi

if [[ "$STAGE" == "test" ]]; then             # prereg §17: evaluated once on test, after the v1 freeze
  need $D/final_val.done $V1/results/gt_events_test.csv
  [[ -e $W/results/gt_events_test.csv ]] || cp $V1/results/gt_events_test.csv $W/results/
  step freeze     python scripts/26_registered_analyses.py $S $TOK --freeze 1214 --fusion-tag cf
  step test_once  python scripts/11_evaluate.py $S $TOK --fusion-tag cf --gt-events $W/results/gt_events_test.csv --require-e5
  step registered_test python scripts/26_registered_analyses.py $S $TOK --split test --fusion-tag cf
  step final_test python scripts/36_final_table.py $S --v1 work --v1b work_v1b --split test
  echo "== v1b test finished $(date '+%m/%d %H:%M'): work_v1b/results/test_report_cf.json, registered_*_test_cf.csv"
fi
