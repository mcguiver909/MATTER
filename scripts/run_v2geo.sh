#!/usr/bin/env bash
# v2geo (prereg §20, 12/09, after the val RAVE results of v1b): v1b + the geometry check of existence candidates
# (MoGe-3 depth sign behind / in front of the last location, RAFT flow exit / entry; matter/measure/geo_check.py) and
# caption words that name no object left out. Stage B only: the stored perception (work/raw) is reused, no GPU.
# Separate work folder (work_v2geo); work/ and work_v1b/ are never touched. Resumable like run_v1b.sh.
#
#   export S="--set paths.videos=... paths.metadata=..."      # the same S as always
#   mkdir -p work_v2geo
#   bash scripts/run_v2geo.sh probe                                        # val only (~30 min): outcome shift vs v1b
#   nohup bash scripts/run_v2geo.sh val  >> work_v2geo/chain.log 2>&1 &   # remeasure all splits ... val + RAVE val
#   nohup bash scripts/run_v2geo.sh test >> work_v2geo/chain.log 2>&1 &   # once, after the val run
#
# Needs (read only): work/raw, work/videos.pkl, work/statements*.pkl, work/features/videomae_*.npz,
# work/measure_choice.txt, work/results/m0_sw_val.csv (45, for the RAVE time table).
set -uo pipefail
cd "$(dirname "$0")/.."
STAGE="${1:-}"
[[ "$STAGE" == "probe" || "$STAGE" == "val" || "$STAGE" == "test" ]] || { echo "usage: bash scripts/run_v2geo.sh probe|val|test"; exit 2; }
[[ "${S:-}" == --set* ]] || { echo "S is not set (export S=\"--set paths.videos=... paths.metadata=...\")"; exit 2; }
V1=work; W=work_v2geo; D=$W/chain
WORKERS="${WORKERS:-16}"
need() { for f in "$@"; do [[ -e "$f" ]] || { echo "[FAIL] missing $f"; exit 1; }; done; }
need $V1/raw $V1/videos.pkl $V1/measure_choice.txt $V1/features/videomae_e3_cf.npz
mkdir -p "$D" $W/features
# v1 measurement choice (M1/M4 ...) + the v2geo switch; every step gets the same tokens
TOK="$(cat $V1/measure_choice.txt) paths.work=./$W measure.existence_check=v2geo"

step() {      # step <name> <command...>
  local name=$1; shift
  if [[ -f "$D/$name.done" ]]; then echo "[skip] $name (done $(cat "$D/$name.done"))"; return 0; fi
  echo "[start $(date '+%m/%d %H:%M')] $name: $*"
  if "$@"; then date '+%m/%d %H:%M' > "$D/$name.done"; echo "[ok $(date '+%m/%d %H:%M')] $name"
  else echo "[FAIL $(date '+%m/%d %H:%M')] $name — fix, then run the same command again (finished steps are skipped)"; exit 1; fi
}

setup_w() {  # read-only links to v1 inputs; videos.pkl is copied because 05b rewrites it
  local R; R=$(cd $V1 && pwd)
  [[ -e $W/raw ]] || ln -s "$R/raw" $W/raw
  for f in statements.pkl statements_llm.pkl; do [[ -e $V1/$f && ! -e $W/$f ]] && ln -s "$R/$f" $W/$f; done
  for f in $V1/features/videomae_*.npz; do [[ -e $W/features/$(basename "$f") ]] || ln -s "$R/features/$(basename "$f")" $W/features/; done
  [[ -e $W/videos.pkl ]] || cp $V1/videos.pkl $W/videos.pkl
  ls -l $W $W/features
}

if [[ "$STAGE" == "probe" ]]; then       # 12/11: val only, ~30 min on CPU; answers "does v2geo change the outcomes?"
  step tests      python -m pytest -q tests
  step setup      setup_w
  python - <<'PY'
import pandas as pd
V = pd.read_pickle("work_v2geo/videos.pkl")
V[(V.split == "val") & V.subset.isin(["P", "HN", "CN"])][["video_id"]].to_csv("work_v2geo/probe_ids.csv", index=False)
print("probe ids:", (V.split == "val").sum())
PY
  step probe_remeasure python scripts/05_remeasure.py $S $TOK --out series --workers "$WORKERS" --skip-existing \
                    --ids work_v2geo/probe_ids.csv --note "12/11 v2geo probe (val only)"
  python scripts/50_probe_exist.py $S --a work_v1b --b work_v2geo --ids work_v2geo/probe_ids.csv | tee $W/probe_result.txt
  echo "== probe finished $(date '+%m/%d %H:%M'): $W/probe_result.txt"
fi

if [[ "$STAGE" == "val" ]]; then
  step tests      python -m pytest -q tests
  step setup      setup_w
  step remeasure  python scripts/05_remeasure.py $S $TOK --out series --workers "$WORKERS" --skip-existing \
                    --note "12/09 v2geo existence check (prereg §20)"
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
  step rave_val   python scripts/44_rave_eval.py $S --split val --v1b $W --tag v2geo
  echo "== v2geo val finished $(date '+%m/%d %H:%M'): work/results/rave_*_val_v2geo.csv"
fi

if [[ "$STAGE" == "test" ]]; then             # prereg §20: evaluated once on test
  need $D/rave_val.done $V1/results/gt_events_test.csv
  [[ -e $W/results/gt_events_test.csv ]] || cp $V1/results/gt_events_test.csv $W/results/
  step freeze     python scripts/26_registered_analyses.py $S $TOK --freeze 1214 --fusion-tag cf
  step test_once  python scripts/11_evaluate.py $S $TOK --fusion-tag cf --gt-events $W/results/gt_events_test.csv --require-e5
  step registered_test python scripts/26_registered_analyses.py $S $TOK --split test --fusion-tag cf
  step rave_test  python scripts/44_rave_eval.py $S --split test --v1b $W --tag v2geo
  echo "== v2geo test finished $(date '+%m/%d %H:%M'): work_v2geo/results/test_report_cf.json, work/results/rave_*_test_v2geo.csv"
fi
