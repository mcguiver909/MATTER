# BLOCKERS_AND_DECISIONS — MATTER pilot

## 승인 필요 (하지 않고 제안만)
- raw 재추출(04_extract) — 손 트랙 부족이 프롬프트 문제로 확인될 경우
- VideoMAE scene-fold 재학습(T17b) — GPU ≥2 h
- DINO 전체 프레임 임베딩(T20 후보 생성 확장) — GPU 1–2 h
- test 평가 시점(freeze 후 1회)
- git push

## 사람 주석 대기
- H1 `gt_miss_review.csv` (68) — 혜진·자연, 20% 이중
- H2 DINO 시계열 유효성 확인 (69b 대표 사례)
- H3 블라인드 사람 시트 (63 수정판 → 66)

## 자율 판단 기록
- 2026-12-12 · I-20 comotion 카메라 pan: 2트랙 장면에서는 배경 기준이 없어 완전 수정 불가 → xfail로 문서화, RAFT 흐름이 있을 때만 보정(미구현, 보류)
- 2026-12-12 · M2/M4(VideoMAE 윈도)는 누수(I-02)로 N/A 유지; `--allow-vm-leak`로만 표시 가능

## 막힌 것
- (없음)
