<div align="center">

# MATTER

**Matter Matters: Detecting Object Appearance and Disappearance in Generated Videos**

Hyejin Kang · Jayeon Park — School of Convergence, Sungkyunkwan University · Intelligent Vision (COM3034), Fall 2026

</div>

<p align="center"><img src="docs/overview.png" width="92%" alt="MATTER overview"></p>

Video generators often keep a scene looking right while its **objects** do not stay put: a spoon vanishes from a
table, a block appears from nowhere. MATTER asks whether such an event can be **found, and pointed at**: which
object appeared or vanished, and when.

A missing mask is not evidence by itself. An object that went behind a box, left the frame or was split by the
tracker is not gone. MATTER reports a vanish (V1, E: 1 → 0) or an appearance (V2, E: 0 → 1) only after the
candidate passes a crop re-check around its time, was visible long enough before (or after) it, and can be checked
for long enough inside the video; otherwise the candidate is held. Each event carries its object, time, rarity Z
among violation-free videos and evidence confidence C:

```
violation   spoon / rigid    V1 vanish   t = 1.3 s   Z = 3.4   C = 0.86
held        cup / rigid      V1 vanish   reason: short_run (visible < 0.5 s before it)
consistent  ball / rigid     tracked, no verified appearance or disappearance
```

**Scope and history.** MATTER was built as a per-material conservation auditor: relative volume a³ for rigid
objects, fill level h/H for liquids, with interaction-aware admissible changes (pouring, wiping, cutting) and
thresholds calibrated on violation-free videos. On the development split only the existence events gave reliable
evidence (rigid size changes had to exceed about 58% within 0.5 s to stand out; liquids lacked violation-free
calibration data and their masks flicker), so the evaluation reported here centres on rigid appearance and
disappearance. The quantity rules stay in the code and in the pre-registered comparisons; why they fall short is
reported as a limitation ([docs/PREREGISTRATION_1207.md](docs/PREREGISTRATION_1207.md) §13–§19).

## Highlights

- **Verified existence events with object and time**: SAM 3.1 tracks the caption's nouns (DINOv2 re-links
  identities); every vanish / appear candidate is re-checked on crops (v1b) and held when it cannot be checked.
- **Physion-Eval-RAVE** (Rigid Appear–Vanish Events): the subset of Physion-Eval whose expert annotations describe
  a rigid object appearing or vanishing, curated by a fixed rule before any score on it was computed; the expert
  sentences give the times.
- **Three questions, each against a baseline**: does MATTER flag these videos (vs. a fine-tuned VideoMAE-B, M0, and
  M0 with MATTER features, M4, at the same false-alarm rate)? Does it point at the right moment (vs. M0 on sliding
  windows, the raw tracker without checks, a constant and chance)? Does it name the right object?
- **Calibrated, not tuned**: thresholds are quantiles of violation-free training videos with a minimum-data rule;
  operating points are fixed on validation and test is read once (pre-registered).

## Paper ↔ code

| In the paper | Produced by |
|---|---|
| RAVE: detection, time, object (main analysis) | `44_rave_eval.py` (+ `45_m0_sliding.py` for the M0 time baseline) |
| Registered E3: M0 vs M4 (and the rules) | `10_train_fusion.py`, `10b_late_fusion.py`, `11_evaluate.py`, `36_final_table.py` |
| Existence check v1 vs v1b | `36_final_table.py`, `43_v1_vs_v1b_cases.py` |
| Fig. 3a measured level vs. human marks (limitation) | `24_level_vs_human.py` |
| Fig. 3b event times vs. expert time stamps (E5) | `11_evaluate.py --gt-events …` (`e5_pairs*.csv`) |
| Fig. 3c evidence funnel, verdict stages | `25_theta_diag.py` (`funnel.csv`), `26_registered_analyses.py` (cascade) |
| Fig. 3d generator × material × pattern | `29_results_figure.py` (draws all four panels) |
| Teaser | `30_teaser_candidates.py` |
| Table 2 main results (rule ladder, M0 … M4, M4-late) | `07_run_rules.py`, `10_train_fusion.py`, `10b_late_fusion.py`, `11_evaluate.py` |
| Condition-removal table, AURC | `11_evaluate.py` (paired M4 vs. M4-mat / M4-I / M4-Unknown / M4-V6), `26_registered_analyses.py` |
| Data at a glance (scale by unit) | `31_scale_stats.py` |
| Calibration evidence table | `06_calibrate.py` |
| Rigid manipulation tests | `13_stress_test.py` (`input` = rgb or stored) |
| Sensitivity (min. scenes 10/20/50, α 0.005/0.05) | `18_sensitivity.py` |
| Label quality | `15_review_stats.py` |
| External judges | `28_external_judges.py`, `run_external.sh` |

## Installation

Linux or WSL2 with an NVIDIA GPU (tested target: RTX 3090, 24 GB). MoGe-3 depends on Triton, so native Windows
and macOS are not supported.

```bash
git clone https://github.com/mcguiver909/MATTER.git matter && cd matter
bash env/setup.sh matter            # Python 3.12, torch 2.10 (CUDA 12.8), SAM 3 and MoGe at pinned commits
conda activate matter
hf auth login                       # SAM 3.1 weights are gated: request access on the model page first
bash scripts/download_models.sh     # SAM 3.1, MoGe-3, DINOv2-S, CLIP B/32, VideoMAE-B, RAFT, Qwen3-8B
python scripts/00_check_env.py      # GPUs, packages, model access
```

Model weights live in the Hugging Face / torch caches, never in this repository.

## Quick start: audit one video

```bash
python scripts/run_matter_demo.py path/to/video.mp4 \
    --caption "A person pours water from a kettle into a glass on the table."
```

The output is JSON: a verdict (`violation` / `consistent` / `unknown`), every event with object, material,
pattern, time, Z (rarity among normal videos) and C (evidence confidence), the detected interactions, and
coverage. It uses the thresholds calibrated in step 4 below.

## Testing on unseen data

The **test split** of `data/physion_eval_splits.csv` (681 processed videos: 348 P, 158 HN, 175 CN, from source
scenes that appear in no other split) was never used for training, calibration, threshold choice or model
selection, and is evaluated once (pre-registered, 12/14). Videos are downloaded from Physion-Eval; captions
come from its metadata file.

```bash
# the unseen videos (file names and subsets only; no captions or expert text in this repository)
python -c "import pandas as pd; d=pd.read_csv('data/physion_eval_splits.csv'); print(d[(d.split=='test') & d.processed][['filename','subset']].head())"

# one unseen video, with the thresholds frozen on 12/14 (release/, see below)
python scripts/run_matter_demo.py /data/physion_eval/videos/P27_103_302_ed68936ca5181def_i2v_a14b.mp4 \
    --caption "<the caption of this video in the Physion-Eval metadata>" \
    --thresholds release/thresholds_mat.pkl --tau-c <τ_C in release/rule_settings.csv, row R-full>

# the whole test split, as reported in the paper (after steps 1–10 below)
bash scripts/run_chain.sh mon
```

`release/` holds the frozen R-full thresholds and settings (numbers only, no dataset text). Until it is filled on
12/14, calibrate your own thresholds with step 4 and leave out `--thresholds`.

## Reproducing the experiments

Point the scripts at the Physion-Eval release (videos are not redistributed here):

```bash
S="--set paths.videos=/data/physion_eval/videos paths.metadata=/data/physion_eval/meta/all_metadata_with_caption.json"
```

| Step | Command | What it does |
|---|---|---|
| 1 | `python scripts/01_build_index.py $S` | index of 9,569 videos, 2,269 source scenes |
| 2 | `python scripts/02b_llm_statement_labels.py $S` | label each expert sentence (conservation? pattern? material?) with a local LLM |
|   | `python scripts/02_labels_and_splits.py $S` | subsets P / P-unknown / P-out / HN / CN / U, 70/10/20 split by source scene |
| 3 | `python scripts/04_extract.py $S --only configs/pilot16.txt`<br>`python scripts/12_pilot_cards.py $S` | pilot run: 16 videos, result cards per module |
|   | `python scripts/04_extract.py $S --shard g --nshards 4` (one per GPU) | full extraction: 3,231 videos (all P and CN, 602 HN sampled by source scene); SAM tracking fails on 42, so 3,189 remain |
|   | `python scripts/05_remeasure.py $S --workers 16` | re-measure from the stored perception output (about 160 min on CPU) |
|   | `python scripts/22_level_windows.py $S` → people mark the windows → `python scripts/24_level_vs_human.py $S --marks …`<br>`python scripts/27_choose_measure.py $S --marks data/level_marks_Hyejin_Kang.csv` | human check of the liquid level on training videos; measurement switches adopted one at a time by fixed criteria |
|   | `python scripts/05b_resolve_p_unknown.py $S` | assign "material not stated" violations from the materials seen in the video |
| 4 | `python scripts/06_calibrate.py $S --secondary` | thresholds from violation-free training videos (+ a supplementary CN+HN set), plus a per-combination sample-count table |
|   | `python scripts/25_theta_diag.py $S` | threshold diagnostics: top residual windows, leave-one-scene-out θ, endpoint-median check |
| 5 | `python scripts/07_run_rules.py $S` | rule engines and baselines; τ_C and τ_video chosen on validation |
| 6 | `python scripts/08_build_features.py $S --caption` | MATTER (41-d), caption, quality and raw-quantity features |
|   | `python scripts/09_train_videomae.py $S --task e3` | VideoMAE-B fine-tuning on the full training split (M0; features of val / test) |
|   | `python scripts/09_train_videomae.py $S --task e3 --fold k` for k = 0…4<br>`python scripts/09b_crossfit_features.py $S --task e3` | cross-fitted training features: each scene fold comes from a model that did not see it |
|   | `python scripts/10_train_fusion.py $S --vfeat-tag cf` | fusion models on the cross-fitted features (main; 3 seeds) |
|   | `python scripts/10b_late_fusion.py $S --vfeat-tag cf` | M4-late: M0 score + MATTER evidence summary (out-of-fold stacking, 3 seeds), added to the same score file |
|   | `python scripts/10_train_fusion.py $S --task e3` | the same fusion models on the plain (not cross-fitted) VideoMAE features, for comparison |
| 7 | `python scripts/26_registered_analyses.py $S --split val --fusion-tag cf` | registered strata (material, liquid present), same-set M0 / M4, coverage cascade, AURC |
|   | `python scripts/26_registered_analyses.py $S --freeze 1214 --fusion-tag cf` | copy every output with a checksum manifest before the test run |
|   | `python scripts/17_build_gt_events.py $S --split test` | expert time stamps of the test events (E5) |
|   | `bash scripts/run_external.sh dev` / `test` | released physics judges (VideoCon-Physics, VideoPhy-2) as external baselines, in a separate environment ([docs/EXTERNAL_JUDGES.md](docs/EXTERNAL_JUDGES.md)) |
|   | `python scripts/11_evaluate.py $S --fusion-tag cf --gt-events work/results/gt_events_test.csv --require-e5` | test-set report, run once (E5 on V1–V4 with matched / all events and the median time error) |
|   | `python scripts/29_results_figure.py $S` · `python scripts/30_teaser_candidates.py $S` | results figure of the paper and teaser candidates, from saved outputs |
|   | `python scripts/31_scale_stats.py $S` (`--include-test` only after the test run) | scale of the study per unit: videos, scenes, frames, tracks, windows, interactions |

**Physion-Eval-RAVE (prereg §19).** After the v1b run (`bash scripts/run_v1b.sh val`):

```bash
python scripts/44_rave_eval.py $S --split val                    # counts, A detection, B time, B' given a flag, C object
CUDA_VISIBLE_DEVICES=0 python scripts/45_m0_sliding.py $S --split val
python scripts/44_rave_eval.py $S --split val                    # again, now with the M0 sliding-window baseline
python scripts/44_rave_eval.py $S --sheet --n 50                 # label-check list (val + test RAVE, fixed order)
python scripts/44_rave_eval.py $S --precision --human <checker CSV>
# test, once, after the freezes (the val thresholds and window rule are reused unchanged):
CUDA_VISIBLE_DEVICES=0 python scripts/45_m0_sliding.py $S --split test
python scripts/44_rave_eval.py $S --split test
```

Outputs in `work/results/`: `rave_counts_*`, `rave_detection_*`, `rave_time_*` (hit rates with chance),
`rave_time_conditional_*`, `rave_time_diff_*` (bootstrap differences, median errors on videos both methods
predicted), `rave_caption_ceiling_*`, `rave_time_videos_*` (per video, for figures), `rave_thresholds.json` and
`m0_sw_rule.json` (fixed on val).

Steps 3–7 as one resumable chain: `bash scripts/run_chain.sh fri` (measurement adoption → re-measure → calibration
→ rules → features → fusion → validation analyses) and `bash scripts/run_chain.sh mon` (freeze → test once →
registered test analyses → sensitivity). Each finished step is recorded in `work/chain/` and skipped on a re-run.

Optional analyses: `13_stress_test.py` (known-answer perturbations), `14_error_attribution.py` (cause of each
event), `17_build_gt_events.py` (event ground truth for E5), `18_sensitivity.py`, `19_diagnostics.py`
(generator × material × pattern, best-of-N), `20_real_videos.py` (false alarms on real footage).

Our subsets and splits (video ids only, no text) are exported by `23_export_splits.py` to
`data/physion_eval_splits.csv` (the human level marks used in step 3 are in `data/level_marks_Hyejin_Kang.csv`), so the same P / HN / CN sets and scene-level splits can be used without re-running
the LLM labels. Step-by-step server checklist (Korean): [docs/RUN_GPU.md](docs/RUN_GPU.md); pre-registered
reports: [docs/PREREGISTRATION_1207.md](docs/PREREGISTRATION_1207.md); schedule: [docs/RUNBOOK.md](docs/RUNBOOK.md).

Long jobs survive a dropped SSH connection with `nohup` (`nohup bash scripts/run_chain.sh fri >> work/chain.log 2>&1 &`,
follow with `tail -f work/chain.log`). Do not edit `run_chain.sh` while a chain is running.

## What is compared

| | Model | Idea |
|---|---|---|
| Rule engines | **R-exist (MATTER, final)** | R-full's engine with existence events (V1/V2) only, on the v1b existence check |
| | R-full | material-aware quantities + material thresholds + interaction-conditioned 𝒜 (+ V6, Unknown here: its bound cannot be calibrated) |
| | R-mat → R-mat-obs → R-agn | ablation ladder: remove interactions, then material thresholds, then material quantities |
| | R-pvb, R-pvb-cal | PVBench's object checks (size CV, count jumps) as published, and on MATTER's calibrated measurements |
| Learned | **M0** | VideoMAE-B fine-tuned on the same labels (the course baseline) |
| | **M4** | M0 + the 41-d MATTER summary |
| | M0+Raw-q, M0+Raw-q⁺, M0+Cap, M0+Liq, M0+Qual | controls: raw quantities, same raw information without rules, caption, liquid present, measurement quality |
| | **M4-late** | M0's score corrected by a fixed 4-value MATTER evidence summary (logistic regression on out-of-fold M0 scores); videos where MATTER could check nothing keep M0's order. The main M4 is whichever of M4 / M4-late is higher on validation (pre-registration §12) |
| | M4-mat, M4-I, M4-Unknown, M4-V6 (and M4-late-…) | M4 (or M4-late) with one condition removed: material-specific quantity, interactions, abstention, missing expected change |
| External | VideoCon-Physics, VideoPhy-2 judge | released physics judges on the same videos, reported only if they pass a format check on validation |

RAVE (main analysis, prereg §19): RAVE videos vs clean / other physics errors / both, scored by AUROC and by the
detection rate at the final rule's false-alarm rate (thresholds fixed on validation); one predicted time per video
scored within ±0.5 s (±1 s) of any expert time or interval, against M0 on sliding windows, the earliest unverified
track end / start, a constant and chance; object agreement for MATTER.

Registered tasks: E1 P vs clean, E2 P vs other physics errors, **E3 P vs both (registered main)**, E4 any violation vs clean (learned
models only; rule engines audit conservation), and E5: predicted V1–V4 events matched one-to-one to expert time
stamps within ±0.5 s, reported as matched / all expert events with the median absolute time error. The main metric is AUROC, with AP, an operating point fixed on
validation, and scene-level bootstrap CIs. Rule engines are scored on the full test set (Unknown = no evidence)
and on their common evaluable subset.

## What we wrote and what we reuse

| Component | Origin (pinned) | What we did | Files |
|---|---|---|---|
| SAM 3.1 | facebookresearch/sam3 @ 31cb7e6 | wrapped; patched to expose the tracker's per-frame score; per-frame detector to fit 24 GB | `matter/perception/sam3_tracker.py` |
| MoGe-3 | microsoft/MoGe @ 74fbce0 | used as is (point maps) | `matter/perception/geometry.py` |
| RAFT | torchvision | used as is | `matter/perception/flow.py` |
| DINOv2-S, CLIP B/32 | Hugging Face | used as is (ID re-linking; caption embeddings; material comes from the reviewed noun table `docs/noun_materials.csv`) | `matter/perception/reid.py` |
| VideoMAE-B | MCG-NJU/videomae-base | fine-tuned (layer decay, drop path added), cross-fitted features | `matter/models/videomae.py`, `scripts/09*` |
| PVBench | commit 2fe76a9 | R09 / R21 checks re-implemented for the R-pvb baseline | `matter/engine/rules.py` |
| Qwen3-8B | Hugging Face | used as is for label extraction and the noun-material draft | `matter/data/llm_labels.py`, `matter/data/noun_materials.py` |
| everything else | — | written by us: measurement, interactions, admissible change, V1–V6, calibration, features, fusion head, evaluation, scripts | `matter/measure`, `matter/engine`, `matter/features.py`, `matter/models/fusion.py`, `matter/eval`, `matter/pipeline.py`, `scripts/` |

Licences and sources: [THIRD_PARTY.md](THIRD_PARTY.md).

## Repository layout

```
matter/
  perception/   SAM 3.1 tracking (+ tracker scores, best start frame, crop re-check), ID linking, MoGe-3, RAFT, DINOv2/CLIP, prompts
  measure/      rigid a³ with background scale fix, liquid h/H, existence checks, pour / wipe / cut detection
  engine/       admissible change, residuals, V1–V6, Z and C, calibration with the minimum-data rule, rule engines and baselines
  data/         index, sentence labels (LLM and keyword rules), source-scene splits
  models/       VideoMAE-B fine-tuning (+ drop path), fusion head (focal loss)
  eval/         AUROC / AP / operating point, event matching, scene bootstrap
  pipeline.py   video -> per-object series      features.py   fixed-length summaries
  diagnostics.py   stress tests and evidence for error analysis
scripts/        numbered steps 00–31, run_chain.sh, run_external.sh and the demo
tools/          review_viewer.html (label check), annotate.html (optional measurement marks), videophy2_rule_raw.py
configs/        default.yaml, pilot list, excluded files
tests/          CPU tests on synthetic data (python -m pytest)
docs/           RUNBOOK.md (schedule), PREREGISTRATION_1207.md, MEASURE_FIX_PLAN.md, RUN_GPU.md, PLAN_AUDIT.md (12/4), figures
```

## Notes

- **SAM 3.1 scores.** `out_probs` in the official video API is the score at first detection, not a per-frame
  confidence. The wrapper exposes the tracker's per-frame score and uses it as tracking confidence.
- **Labels.** Physion-Eval provides "physics violation: yes / no" and a free-text expert explanation. Whether a
  violation concerns *conservation*, and of which material, is extracted from that text by a local LLM. A
  human check reports its accuracy: 40 sentences by one annotator, then 200 sentences by a second annotator
  (`02d_label_sheet_200.py`, `15_review_stats.py`).
- **Excluded file.** One Kling 2.5 video is truncated to 1.25 s (`configs/bad_videos.txt`).
- **Runs.** Perception ran on 4× RTX 3090 for 3,231 videos (42 SAM tracking failures). The CPU tests cover
  measurement, interactions, engine, features, evaluation and script wiring on synthetic data.

## Acknowledgements and licences

Physion-Eval (PhysionLabs), SAM 3 / 3.1 (Meta, SAM License), MoGe (Microsoft, MIT), RAFT (torchvision),
DINOv2 (Apache-2.0), CLIP (MIT), VideoMAE (CC BY-NC 4.0, non-commercial use only), PVBench (logic
re-implemented, MIT; see its patent notice), Qwen3 (Apache-2.0), SheetJS (Apache-2.0). See
[THIRD_PARTY.md](THIRD_PARTY.md). The name MATTER is unrelated to the CVPR 2022 method of the same name.
