# v3.1 addendum (12/12 03:00) — research question simplified; output structure; v3 preserved

Applies on top of `MATTER_FINAL_RESEARCH_AND_PAPER_PLAN_v3.md` (unchanged). Full detail: `MATTER_PILOT_EXECUTION_PLAN.md`.

1. **One research question.** Can an explicit physical-context vector improve the verification of object-permanence
   violations in generated video? Core study = oracle-conditioned verification (object + candidate time given);
   extension = automatic detection with the existing proposal/tracking pipeline. Core results do not depend on
   proposal/tracking quality.
2. **Method kept.** Four context groups C = [C_S; C_T; C_R; C_I] from frozen caches; final decision by a learned head
   (logistic first, small MLP second); Gaussian/GMM normal-density models kept only as comparison; rule verifier as M0.
3. **Output.** Continuous violation score s; evidence reliability r (non-learned, from observed sources + tracking
   stability); abstention as selective prediction on r (no Unknown class; a missing feature never abstains by itself);
   evidence record per candidate (occlusion / frame exit / relocation / interaction / tracking / post-window).
4. **Models M0–M4** (rule, history, VideoMAE window, context, VideoMAE+context) on identical candidates, scene folds,
   windows. VideoMAE whole-video classification is never compared to event-level verification as the same task.
5. **Ablations.** Group removal, source removal (sam/moge/recheck/link; raft/dino currently absent and stated),
   controlled shuffle, missingness-only, type+length-only; logistic coefficients reported, not read as causality.
6. **Metrics.** Candidate-level AUROC/AP, per-cause FP at 0.1 FP/video, violation recall, coverage / selective risk /
   abstention rate; event-level metrics for the extension; training logs and checkpoints as v2 §14–15.
7. **Labels.** No new training labels; human sheet (63) for evaluation of cause heuristics.
8. **Removed from the core.** Vocabulary expansion, hand regions, DINO patch channel, re-extraction, event NMS/τ tuning,
   FR as a separate class (R candidates remain inside the candidate set).
