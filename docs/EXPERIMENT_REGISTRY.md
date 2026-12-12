# EXPERIMENT_REGISTRY — MATTER pilot

| id | date | table | commit | command | inputs (path, mtime) | outputs | n_pos | n_scenes | key numbers (AUROC, CI) | insufficient? | note |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E000 | 2026-12-12 03:1x | candidates (smoke 60, Hailuo only) | 4af0d4a (pre-fix) | 61/62 --limit 60; 64 --folds 3 --fast; 65 | work_v1b/raw | pilot_smoke.zip (사용자 보관) | 2 | ~39 videos | 무의미(양성 2) | YES | 수정 전 코드. 깔때기 44→26→9, 0.8 s/video |
