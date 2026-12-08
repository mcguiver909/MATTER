<div align="center">

# MATTER

**Matter Matters: Auditing Material Conservation in Video Generation**

Hyejin Kang · Jayeon Park — Sungkyunkwan University, Intelligent Vision (COM3034), Fall 2026

</div>

<p align="center"><img src="docs/overview.png" width="92%" alt="MATTER overview"></p>

Video generators often draw a scene that looks right while the **amount** of what is in it drifts: a fork
vanishes from a hand, water pours into a cup whose level never rises, a block reappears from nowhere.
**MATTER** finds these material-conservation violations and reports **which object, when, and how**.

The audit itself is not trained. Frozen perception models give each object a quantity that suits its material:
relative volume a³ for rigid objects, fill level h/H for liquids in containers. Detected interactions (pouring, wiping,
cutting) set how much change is *admissible*. Anything outside that range becomes an event
(output format; the values are illustrative):

```
violation  (cup / liquid)   V6  "poured for 3.0 s, level did not rise"   t = 5.3 s   Z = 2.9   C = 0.81
```

## Highlights

- **Material-aware state** x(t) = [material, existence, count, quantity, validity], measured per object with
  SAM 3.1, MoGe-3, RAFT, DINOv2 and CLIP (all frozen). Monocular depth-scale drift is removed against the static
  background, so a camera dolly is not read as a shrinking object.
- **Interaction-conditioned admissible change** 𝒜 = [l, u]. Pouring, wiping and cutting are detected from
  evidence only, never from their outcome. That is what keeps "poured, but nothing changed" (V6) decidable.
- **Six temporal patterns** V1–V6 (sudden drop / rise, gradual drop / rise, abnormal recovery, expected change
  missing), all from a single residual r = max(l − Δ̃, 0, Δ̃ − u).
- **Calibrated, not tuned.** Every threshold is a quantile of violation-free videos, with a minimum number of
  source scenes and bootstrap CIs. Weak evidence is reported as *Unknown*, not as "fine".
- **Drop-in evidence for learned models.** A 41-d summary plugs into a VideoMAE-B classifier (M4) and is
  compared against the plain VideoMAE baseline (M0) and information-matched controls. VideoMAE-B and the fusion
  head are the only trained parts; training-video features are cross-fitted so M4 does not see overfit features.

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
| 7 | `python scripts/26_registered_analyses.py $S --split val --fusion-tag cf` | registered strata (material, liquid present), same-set M0 / M4, coverage cascade, AURC |
|   | `python scripts/26_registered_analyses.py $S --freeze 1214 --fusion-tag cf` | copy every output with a checksum manifest before the test run |
|   | `python scripts/17_build_gt_events.py $S --split test` | expert time stamps of the test events (E5) |
|   | `bash scripts/run_external.sh dev` / `test` | released physics judges (VideoCon-Physics, VideoPhy-2) as external baselines, in a separate environment ([docs/EXTERNAL_JUDGES.md](docs/EXTERNAL_JUDGES.md)) |
|   | `python scripts/11_evaluate.py $S --fusion-tag cf --gt-events work/results/gt_events_test.csv --require-e5` | test-set report, run once (E5 on V1–V4 with matched / all events and the median time error) |
|   | `python scripts/29_results_figure.py $S` · `python scripts/30_teaser_candidates.py $S` | results figure of the paper and teaser candidates, from saved outputs |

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

Long jobs survive a dropped SSH connection inside `tmux` (`tmux new -s matter`, detach with `Ctrl-b d`).

## What is compared

| | Model | Idea |
|---|---|---|
| Rule engines | **R-full (MATTER)** | material-aware quantities + material thresholds + interaction-conditioned 𝒜 + V6 |
| | R-mat → R-mat-obs → R-agn | ablation ladder: remove interactions, then material thresholds, then material quantities |
| | R-pvb, R-pvb-cal | PVBench's object checks (size CV, count jumps) as published, and on MATTER's calibrated measurements |
| Learned | **M0** | VideoMAE-B fine-tuned on the same labels (the course baseline) |
| | **M4** | M0 + the 41-d MATTER summary |
| | M0+Raw-q, M0+Raw-q⁺, M0+Cap, M0+Qual, M3 | controls: raw quantities, same raw information without rules, caption only, measurement quality only, no interactions |

Tasks: E1 P vs clean, E2 P vs other physics errors, **E3 P vs both (main)**, E4 any violation vs clean, and
E5 event-level matching (time / pattern / object). The main metric is AUROC, with AP, an operating point fixed on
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
  engine/       admissible change, residuals, V1–V6, Z and C, calibration, rule engines and baselines
  data/         index, sentence labels (LLM and keyword rules), source-scene splits
  models/       VideoMAE-B fine-tuning (+ drop path), fusion head (focal loss)
  eval/         AUROC / AP / operating point, event matching, scene bootstrap
  pipeline.py   video -> per-object series      features.py   fixed-length summaries
  diagnostics.py   stress tests and evidence for error analysis
scripts/        numbered steps 00–30, run_chain.sh, run_external.sh and the demo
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
