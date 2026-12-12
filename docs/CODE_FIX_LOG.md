# CODE_FIX_LOG — MATTER pilot

Format: date · issue ID (docs/MATTER_CODE_AUDIT_REPORT.md) · file · what changed · how verified.
Append new entries at the bottom. Never rewrite history.

## 2026-12-12 (chat session, before hand-off to Claude Code)

| ID | file(s) | change | verified by |
|---|---|---|---|
| I-01 | matter/context.py `flow_at` + 4 RAFT features | `flow_at` returns the true step `dt`; `flow_mag_pre`, `cam_flow`, `flow_out_pre`, `rel_flow_occ` are all `/dt * fps / G_w` (normalised width per second) | tests/audit `test_issue_flow_units_*`, `test_issue_cam_flow_*` |
| I-03 | matter/context.py recheck lookup | exact key first, else same obj_id+kind within ±2 frames | `test_issue_recheck_key_mismatch_with_min_area` |
| I-04 | matter/context.py `match_gt` (+ scripts/62) | one representative violation per expert event (nearest `t_v`, D preferred over R); other matches → unknown; events with no extracted noun → unknown only; `return_idx=True` gives `gt_idx`, `gt_n_match` (instance-ambiguity record) | `test_issue_one_gt_event_labels_several_candidates`, tests/test_context.py |
| I-05 | matter/context.py `relinked_near` | 1 only within ±2 frames of the START of a `link_score<1` run (the re-link moment) | `test_issue_relinked_near_marks_whole_merged_segment` |
| I-06 | matter/context.py occluder set | same-noun tracks covering the reference mask >0.5 are not occluders (per candidate; also for R generation) | `test_issue_duplicate_same_noun_track_is_occluder` |
| I-07 | matter/pilot.py `PilotModel(normal_set=)`; scripts/64 `supervised_cnp` | density/history models fit on CN normals only; supervised default `cn`; extra row `supervised_cnp` = `cn+p` | `test_issue_supervised_and_density_train_on_normal_P` |
| I-08 | matter/pilot.py `tau_inner_oof`; scripts/64 | τ from pooled inner scene-OOF CN scores (3 inner folds × 3 repeats) of the fold-train set; rule/v2 keep in-sample τ; `tau_method` column in models.csv; ablations keep in-sample τ (flagged) | `test_issue_tau_from_in_sample_train_scores` (realised FP/video 0.05–0.10 vs 0.41 before) |
| I-09 | matter/pilot.py `evidence_reliability` | depth counts only when an occluder exists; `occluder_missing` and `hand_missing` removed from r | `test_issue_reliability_penalises_unexplained_disappearance` |
| I-10 | matter/pilot.py `selective_metrics` | `abstain_q_viol_recall` over ALL violations; covered-only version kept as `_covered` | `test_issue_selective_recall_drops_abstained_violations` |
| I-11 | matter/pilot.py `tau_fp_per_video(n_videos=)`, `event_metrics(n_videos=)`; scripts/64 | FP/video and τ denominators = all evaluated CN/HN videos (from videos.pkl fold split), `n_videos_CN/HN` columns | `test_issue_fp_per_video_denominator_*` |
| I-12 | matter/pilot.py `event_metrics`; scripts/64 `gts_from(V.video_id)` | n_gt / coverage / candidate_recall over expert events of ALL fold-val videos | `test_issue_candidate_recall_ignores_gt_videos_without_candidates` |
| I-13 | scripts/64 roundtrip | in-memory fold-0 scores (`mem_scores`) vs fresh-process checkpoint scores | synthetic run: all `ok: True` |
| I-14 | matter/pilot.py density score | robust z of NLL (per-type train-normal median/MAD) instead of ECDF | `test_issue_density_calibrated_score_saturates` |
| I-15 | matter/pilot.py `paired_scene_bootstrap`; scripts/64 `PAIRS` → results/paired_bootstrap.csv; 65 §9b | paired CI of metric differences on the same scene resamples | synthetic run |
| I-16 | scripts/65 | Go/No-Go on `supervised`; `[core]/[comparison]/[extension]` split; positives < 20 → "INSUFFICIENT SAMPLE", core not evaluated; per-fold positives/scenes line | synthetic run |
| I-19/I-28 | scripts/_common.py `smoke_subset`; 61, 62 | one shared sampler, generators round-robin, one video per scene | 60_hand_probe/61/62 synthetic run |
| I-21 | scripts/64 `supervised_history` | same logistic head on HISTORY (4 features) | synthetic run; listed in PAIRS |
| I-22 | matter/pilot.py `fit_logistic` | objective via `logaddexp` (exact gradient) | `test_ok_logistic_gradient_when_saturated` |
| I-23 | scripts/64 features.csv | `missing_rate` = bit rate for MISSING_BITS | — |
| I-02 (partial) | scripts/45 `--split dev` accepted with a leak warning; scripts/64 `--allow-vm-leak` | M2/M4 stay N/A unless explicitly allowed and then labelled leaked | `test_issue_45_rejects_split_dev` |
| smoke | matter/pilot.py `_X` | standardisation sd floor 0.05, z clipped to ±10 (Gaussian val NLL 1e13 on real data) | real 60-video smoke (before), tests |
| smoke | matter/pilot.py `event_metrics(syn=)` | expert nouns mapped through synonym groups for object coverage | tests |
| new | scripts/60_hand_probe.py | diagnostic for the all-zero hand features (mask shapes, hand frames, cover at run ends) | synthetic run |
| new | scripts/64 `--table oracle` | reads `pilot/oracle_<split>.pkl`, writes under `pilot/oracle/` (separate schema/checkpoints) — table itself not yet produced (needs scripts/70) | — |

Open (not fixed): I-17 (blind human sheet + double annotation + κ), I-18 (67 per-fold checkpoints, MLP attribution), I-20 (comotion under camera pan; xfail test), I-24 (checkpoint metadata), I-25 (split file carries test subset labels), I-26/27 (naming/comments), I-29 (end-of-video censoring bit).
