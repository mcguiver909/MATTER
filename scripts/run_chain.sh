#!/usr/bin/env bash
# Resumable experiment chain (RUNBOOK 12/07 schedule). Each finished step leaves work/chain/<step>.done and is
# skipped on the next run; a failed step stops the chain and is retried from that step when you run it again.
#
#   export S="--set paths.videos=... paths.metadata=..."      # the same S as always (must start with --set)
#   tmux new -s chain   # then inside:
#   bash scripts/run_chain.sh fri 2>&1 | tee -a work/chain.log      # Fri 12/11 after the exam -> runs overnight
#   bash scripts/run_chain.sh mon 2>&1 | tee -a work/chain.log      # Mon 12/14 after checking val: freeze + test once
#
# Check from anywhere:  tail -n 30 ~/ghj/matter/work/chain.log ;  ls ~/ghj/matter/work/chain/
# Redo one step:        rm work/chain/<step>.done  (and the steps after it), run again.
set -uo pipefail
cd "$(dirname "$0")/.."
STAGE="${1:-}"
[[ "$STAGE" == "fri" || "$STAGE" == "mon" ]] || { echo "usage: bash scripts/run_chain.sh fri|mon"; exit 2; }
[[ "${S:-}" == --set* ]] || { echo "S is not set (export S=\"--set paths.videos=... paths.metadata=...\")"; exit 2; }
W=work; D=$W/chain; mkdir -p "$D"
MARKS="${MARKS:-data/level_marks_Hyejin_Kang.csv}"      # human level marks (12/08); no code values inside
WORKERS="${WORKERS:-16}"

step() {      # step <name> <command...>
  local name=$1; shift
  if [[ -f "$D/$name.done" ]]; then echo "[skip] $name (done $(cat "$D/$name.done"))"; return 0; fi
  echo "[start $(date '+%m/%d %H:%M')] $name: $*"
  if "$@"; then date '+%m/%d %H:%M' > "$D/$name.done"; echo "[ok $(date '+%m/%d %H:%M')] $name"
  else echo "[FAIL $(date '+%m/%d %H:%M')] $name — fix, then run the same command again (finished steps are skipped)"; exit 1; fi
}
need() { for f in "$@"; do [[ -e "$f" ]] || { echo "[FAIL] missing $f"; exit 1; }; done; }

if [[ "$STAGE" == "fri" ]]; then
  need "$MARKS" $W/level_windows/windows_key.csv $W/features/videomae_e3_cf.npz $W/videos.pkl
  step tests      python -m pytest -q tests
  step adopt      python scripts/27_choose_measure.py $S --marks "$MARKS" --workers 8
  CHOICE=$(cat $W/measure_choice.txt)
  step backup     bash -c "[[ -d $W/series_v3 ]] || mv $W/series $W/series_v3"
  step remeasure  python scripts/05_remeasure.py $S $CHOICE --out series --workers "$WORKERS" --skip-existing \
                    --note "12/11 adopted: $CHOICE"
  step resolve    python scripts/05b_resolve_p_unknown.py $S --redo
  step level_check python scripts/24_level_vs_human.py $S --marks "$MARKS" --variant final=series
  step calib      python scripts/06_calibrate.py $S --secondary
  step thetadiag  python scripts/25_theta_diag.py $S
  step rules      python scripts/07_run_rules.py $S
  step features   python scripts/08_build_features.py $S --caption
  # M4-late (prereg §12) is written into the same score file, so it always runs right after the fusion models
  step fusion_e3  bash -c "python scripts/10_train_fusion.py $S --task e3 --vfeat-tag cf && python scripts/10b_late_fusion.py $S --task e3 --vfeat-tag cf"
  if [[ -f $W/features/videomae_e4_cf.npz ]]; then
    step fusion_e4 python scripts/10_train_fusion.py $S --task e4 --vfeat-tag cf
  else echo "[note] no videomae_e4_cf.npz: E4 learned models skipped (E4 rule results still in 11)"; fi
  if [[ -f $W/features/videomae_e3.npz ]]; then                    # prereg 12/07 §2.1: non-cross-fitted comparison
    step fusion_e3_base python scripts/10_train_fusion.py $S --task e3
  else echo "[note] no videomae_e3.npz: the non-cross-fitted comparison (§2.1) is not available"; fi
  step registered_val python scripts/26_registered_analyses.py $S --split val --fusion-tag cf
  echo "== Friday chain finished $(date '+%m/%d %H:%M'). Look at: work/results/registered_auroc_val_cf.csv,"
  echo "   work/theta_diag/theta_summary.csv, work/level_vs_human/adoption.csv. Monday: bash scripts/run_chain.sh mon"
  echo "   External judges (separate tmux, docs/EXTERNAL_JUDGES.md): GPU=1 bash scripts/run_external.sh dev"
fi

if [[ "$STAGE" == "mon" ]]; then
  need $D/registered_val.done
  step gt_events  python scripts/17_build_gt_events.py $S --split test
  need $W/results/gt_events_test.csv
  [[ $(wc -l < $W/results/gt_events_test.csv) -gt 1 ]] || { echo "[FAIL] gt_events_test.csv is empty: E5 cannot run"; exit 1; }
  step freeze     python scripts/26_registered_analyses.py $S --freeze 1214 --fusion-tag cf
  step test_once  python scripts/11_evaluate.py $S --fusion-tag cf --gt-events $W/results/gt_events_test.csv --require-e5
  if [[ -f $W/results/fusion_scores_e3.pkl ]]; then                # §2.1 comparison: same test run, other features
    step test_base python scripts/11_evaluate.py $S --gt-events $W/results/gt_events_test.csv --require-e5
  fi
  step e5_check   python -c "import json,sys; r=json.load(open('$W/results/test_report_cf.json')); e=r.get('events',{}).get('main_V1-V4'); sys.exit(0 if e and e['time']['N_gt']>0 else 'E5 missing in test_report_cf.json')"
  step registered_test python scripts/26_registered_analyses.py $S --split test --fusion-tag cf
  step sensitivity python scripts/18_sensitivity.py $S
  step results_fig python scripts/29_results_figure.py $S --fusion-tag cf
  step teaser     python scripts/30_teaser_candidates.py $S --fusion-tag cf
  echo "== Monday chain finished $(date '+%m/%d %H:%M'): work/results/test_report_cf.json, registered_*_test_cf.csv,"
  echo "   sensitivity_registered.csv, figures/results_row.pdf, teaser/candidates.csv"
  echo "   External judges (separate): GPU=1 bash scripts/run_external.sh test"
fi
