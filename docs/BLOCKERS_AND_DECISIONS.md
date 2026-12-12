# BLOCKERS_AND_DECISIONS — MATTER pilot

## 승인 필요 (하지 않고 제안만)
- raw 재추출(04_extract) — 손 트랙 부족이 프롬프트 문제로 확인될 경우
- VideoMAE scene-fold 재학습(T17b) — GPU ≥2 h
- DINO 전체 프레임 임베딩(T20 후보 생성 확장) — GPU 1–2 h
- test 평가 시점(freeze 후 1회)
- ~~git push~~ → 2026-12-12 사용자가 허용(아래 "사용자 지시")

## 사람 주석 대기
- H1 `work_v1b/pilot/gt_miss/gt_miss_review.csv`(60행) + `gt_miss_review_B.csv`(12행, 20% 이중) — **준비됨, 주석 가능**. 혜진·자연
- H2 DINO 시계열 유효성 확인 (69b 대표 사례)
- H3 블라인드 사람 시트 (63 수정판 → 66)

## 자율 판단 기록
- 2026-12-12 · I-20 comotion 카메라 pan: 2트랙 장면에서는 배경 기준이 없어 완전 수정 불가 → xfail로 문서화, RAFT 흐름이 있을 때만 보정(미구현, 보류)
- 2026-12-12 · M2/M4(VideoMAE 윈도)는 누수(I-02)로 N/A 유지; `--allow-vm-leak`로만 표시 가능

- 2026-12-12 · CLAUDE.md의 "명령 전 동의·코드 수정 전 확인"과 인수인계 문서의 자율 실행이 어긋남 → 사용자의 "순서대로 읽고 진행해" 지시를 우선함. 금지·승인 항목은 그대로 지킴
- 2026-12-12 · T10 · **가시성 전이 shortcut 위험**: transition_within_0_5s 단독 AUROC vs cn_hard 0.087(뒤집으면 0.913). cn_hard는 정의상 전부 전이가 있고 위반은 17.4%뿐이라서 생김. 위반 vs cn_hard AUROC는 이것만으로 높아질 수 있으므로 단독으로 해석하지 않음
- 2026-12-12 · T09 · 모델 결과를 보기 **전에** 통제 표 `oracle_matched`를 정의함(cn_hard에 위반과 같은 시점 어긋남, cn_easy에 같은 상대 시점). 전이 있음 층의 결측 비트 AUROC는 0.758 → 0.603, area_ref는 0.634 → 0.457. 전체 cn_hard의 전이 AUROC는 0.087 그대로이므로 T11은 전이 유무로 층화한 AUROC를 함께 보고함
- 2026-12-12 · T04 · 4단계 우연 수준 28.9% vs 관측 37.2%(741건). 전문가 시점과 트랙 가시성 변화의 일치가 우연보다 8.3%p 높은 데 그침
- 2026-12-12 · T03 · 인수인계의 "flow share≠1 = 0%" 기준은 쓰지 않음: audit_smoke D는 수정된 특징이 아니라 원시 흐름 간격을 재므로 수정 뒤에도 0%가 될 수 없음(smoke 64.1%, 전체 67.7%)
- 2026-12-12 · T05 · reseg_missing 약 68%로 50%를 넘음 → 보고서에 표시. flow_missing은 거의 0
- 2026-12-12 · T07 · 손 특징 0의 원인: (a) 해상도 불일치는 아님(둘 다 180×320). (b) 손 프롬프트는 항상 있으나 60편 중 22편만 손 트랙이 있음. SAM 마스크끼리 거의 겹치지 않아 hand_ov_pre가 작음. 전체 dev에서는 0이 아님(inside_hand_pre 평균 0.107, ov_hand_at 0.077, hand_missing 39%). raw 재추출은 하지 않음
- 2026-12-12 · T05 · MoGe float16 깊이의 inf 때문에 후보 18,820개 중 4개에서 occ3d_depth_diff가 NaN(모두 CN) → depth_missing으로 처리하고 62·70 재실행
- 2026-12-12 · 환경 · tabulate가 없음 → 설치하지 않고 `_common.md_table`로 대체
- 2026-12-12 · git · `data/physion_eval_splits.csv` 삭제 상태는 작업 시작 전부터 있던 것 → 커밋하지 않음

- 2026-12-12 · T10/T11 · **지름길 0.913 → 끊김 유무 층화, 주 결과는 층 안 비교** (사용자 결정, 모델 학습 전)
  - T층: `transition_within_0_5s`=1인 위반 123행(85 scenes) vs `cn_hard`. N층: 0인 위반 585행(346 scenes) vs 새 대조군 `cn_change` 1,752행(455 scenes, 위반당 2.99). `cn_easy`는 N층의 쉬운 대조군으로 따로 보고
  - `cn_change`: CN judged 트랙의 ±0.5 s 안에 끊김이 없는 시점. 생성기 × 방향 × area_ratio_post_pre 구간 × box_jump 구간마다 N층 위반 수의 3배를 추출(부족 3행). (영상, 명사)당 최대 3행, 1 s 이상 간격
  - 층 안 `transition_within_0_5s` AUROC는 T·N 모두 0.500(층 안에서 상수). 모델 입력인 ±1 s `no_transition`도 T 0.500, N 0.481
  - 주 결과는 층 안 AUROC/AP와 층 안 paired CI(supervised vs supervised_history, supervised_vis, missing_only, type_len_only). 합친 AUROC는 "지름길 포함" 참고값
  - 주 표는 `oracle_matched`, `oracle`은 민감도 확인용(자율 판단, 결과 보기 전): T층 결측 비트만의 AUROC가 0.603 vs 0.758로 대조군의 시점 어긋남까지 맞춘 쪽이 남은 지름길이 작음. N층 위반·cn_change 행은 두 표가 같음
  - 모델은 위반 vs CN 전체(hard+change+easy)로 한 번 학습하고 층별로 평가함(자율 판단)
  - 해석 제한 1: N층은 가시성 특징 2개(area_ratio, box_jump)를 맞췄으므로 supervised − supervised_vis는 "맞춘 가시성 이상의 정보"를 뜻함. "가시성은 쓸모없다"로 읽지 않음
  - 해석 제한 2: N층 위반은 면적비 중앙값이 1.00이고 box_jump=0이 81%. 트랙에서 변화가 거의 안 보이는 사건이 많아, 이에 맞춘 cn_change도 대부분 변화가 거의 없는 시점임
  - 남은 불균형: T층 type_len(방향·run/gap 길이) 0.630, t* 0.392, N층 생성기 0.434, area_ref 0.427

- 2026-12-12 · T11 · **두 번째 지름길: 물체 위치**(사후 발견). 층 안 비교 8개는 모두 CI 하한 > 0이지만, 화면 가장자리까지의 거리(border_dist) 하나가 T 0.693, N 0.620이고 supervised와의 차이는 CI가 0을 포함함. 위반 점수는 같은 트랙의 다른 시점보다 높지 않음(0.506 [0.457, 0.556], 506쌍). 따라서 "맥락이 위반 검증을 돕는다"는 근거로 쓰지 않음. 가능한 원인(미확인): 전문가가 화면 중앙의 물체를 주로 지적함, CN 트랙에 가장자리 물체가 많음
- 2026-12-12 · T11 · **사용자 결정 필요**: (제안) cn_change·cn_hard를 border_dist 구간까지 맞춰 다시 추출하고, 같은 트랙 안 비교를 주 결과에 추가. 결과를 본 뒤의 변경이므로 사후 분석으로 표기. 결정 전에는 표를 바꾸지 않음

## 사용자 지시 (2026-12-12)
- push 허용: main에 바로, `--force` 금지, 작은 커밋(메시지에 T-ID), 커밋 전 `git status`로 work*·*.pkl·*.joblib·PNG 제외 확인, 테스트 실패 상태에서는 push 금지
- 모두 끝나면 마지막 커밋 `DONE: ...`, 막히면 `BLOCKED: <이유>`로 커밋하고 push
- 아래 raw 없는 영상 목록 기록. test 처리 규칙은 freeze 때 정함

## raw 없는 영상 (42개: train 28, val 5, test 9)
확인 방법: `work/logs/extract_fail_*.txt`의 video_id 중 `work_v1b/raw`에 파일이 없는 것을 split 열과 대조. 라벨은 읽지 않음. 실패 로그의 오류는 모두 SAM 추적의 `RuntimeError: No points are provided`.
- train (28): T1_01084, T1_01098, T1_01968, T1_02930, T1_03353, T1_03658, T1_04719, T1_04915, T1_05211, T1_05319, T1_05320, T1_05331, T1_06985, T1_07000, T1_07083, T1_07946, T1_08078, T1_09076, T1_09694, T1_10034, 0edde6ad-6f69-58ea-830e-fdd984e3e10f, 2dcce678-b31d-5a92-9e32-588fbf5934f0, 3d69d7ed-2d81-5709-ae62-a032bd236c98, 6936c66a-d5f5-56f0-a5de-47f8528149fa, aa9b2400-205c-5eb2-ae59-7840bbe0c334, c4ea6bd2-b5df-5947-9ce7-7b63a8a56290, d18e6432-0bbd-57a6-97d2-e4258876db20, fbca3a56-8caa-5455-84e3-ddaf394d0030
- val (5): T1_01339, T1_01789, T1_03563, T1_06603, T1_06815
- test (9): T1_00193, T1_00194, T1_04196, T1_05328, T1_05330, T1_05460, T1_07707, T1_07761, T1_08214
- dev 33편은 61·62·70에서 빠지며, 여기 속한 V1/V2 전문가 사건 29건은 깔때기 분모(1,426)에 들어 있지 않음
- **test 9편의 처리 규칙은 미정. freeze 때 정함**

## 막힌 것
- 2026-12-12 · git push · GitHub 인증 실패(`Invalid username or token`). 서버에 저장된 자격 증명이 유효하지 않음. 사용자가 서버에서 다시 로그인하거나 데스크탑에서 push해야 함. 그동안 로컬 main에 커밋만 함
