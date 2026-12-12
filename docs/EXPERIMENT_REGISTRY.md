# EXPERIMENT_REGISTRY — MATTER pilot

| id | date | table | commit | command | inputs (path, mtime) | outputs | n_pos | n_scenes | key numbers (AUROC, CI) | insufficient? | note |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E000 | 2026-12-12 03:1x | candidates (smoke 60, Hailuo only) | 4af0d4a (pre-fix) | 61/62 --limit 60; 64 --folds 3 --fast; 65 | work_v1b/raw | pilot_smoke.zip (사용자 보관) | 2 | ~39 videos | 무의미(양성 2) | YES | 수정 전 코드. 깔때기 44→26→9, 0.8 s/video |
| E001 | 2026-12-12 | candidates (smoke 60, 생성기 5종) | 08e7586 무렵의 작업 트리 | 60–62 --limit 60; 64 --folds 3 --fast; 65 | work_v1b/raw | work_v1b/pilot_smoke_1212/ | 5 | 미기록 | 해석 안 함(양성 5) | YES | T03, 파이프라인 확인용 |
| E002 | 2026-12-12 11:27 | candidates (전체 dev, 추출만) | 08e7586 + 미커밋 변경(inf 깊이 처리) | 62 --split dev --workers 14 | work_v1b/raw | work_v1b/pilot/candidates_dev.pkl | 277 | T11에서 기록 | 모델 없음 | — | T05 |
| E003 | 2026-12-12 11:33 | oracle (추출·점검) | 08e7586 + 미커밋 변경 | 70; 71 --table oracle | work_v1b/raw | work_v1b/pilot/oracle_dev.pkl, oracle/checks.md | 708 | 381 | 전이 단독 AUROC vs cn_hard 0.087 | — | T09/T10, 모델 없음 |
| E004 | 2026-12-12 11:35 | oracle_matched (추출·점검) | 08e7586 + 미커밋 변경 | 70 --matched; 71 --table oracle_matched | work_v1b/raw | work_v1b/pilot/oracle_matched_dev.pkl, oracle_matched/checks.md | 708 | 381 | 전이 있음 층의 결측 비트 AUROC 0.603 | — | T09/T10, 모델 없음 |
