# MATTER 실행 계획 (확정 12/7 밤)

작업을 시작하기 전에 이 파일부터 읽는다. 단계가 끝날 때마다 상태 칸을 고친다.
근거: 계획서 v3.16, `docs/PREREGISTRATION_1207.md`(6·7절이 우선), 외부 자문 2건(12/7).

**고정 날짜**: 12/11(금) 측정 채택·전체 실행 시작 · **12/14(월) test 1회** · 12/16(수) 발표 · 12/20 23:59 보고서·코드 제출 (i-Campus)
(12/7 밤 변경: 혜진 시험 12/11·12/14. 서버 작업은 금 시험 후, 월 시험 후, 화요일에만. 주말은 체인이 돌고 사람은 쉰다.)

**작업 방식**: Claude가 클라우드 사본에서 고치고 테스트 → 데스크탑 `Downloads\inspect_PhysionLabs__Physion-Eval\matter`가 GitHub 최신과 같은지 확인한 뒤 파일을 넣음 → 혜진이 PowerShell에서 commit·push → 서버 `~/ghj/matter`에서 `git pull` + 테스트. 서버 A창·B창의 tmux 작업은 Ctrl+C·exit 하지 않는다.

## 0′. 12/9 갱신: Physion-Eval-RAVE (이 절이 아래보다 우선, 사전 등록 §19)

메인 평가는 Physion-Eval-RAVE(강체 V1 사라짐 / V2 생김)의 검출·시점·물체. 등록한 E3(M0 대 M4)는 본문에 그대로 싣는다.
v1b를 점수와 상관없이 채택하고 최종 규칙은 R-exist(v1b).

1. 사전 등록 §19를 push한 뒤에 아래를 실행한다(커밋 시각 = 점수 전에 고정한 증거).
2. val (12/9–13):
   ```bash
   bash scripts/run_v1b.sh val                                     # 아직 안 끝났으면
   python scripts/44_rave_eval.py $S --split val                   # 개수, A, B, B', C, 캡션 상한
   CUDA_VISIBLE_DEVICES=0 nohup python scripts/45_m0_sliding.py $S --split val > work/m0_sw_val.log 2>&1 &
   python scripts/44_rave_eval.py $S --split val                   # 45가 끝난 뒤 다시: M0-sw 규칙과 기준값 고정
   python scripts/44_rave_eval.py $S --precision --human work/results/label_check_200_jayeon.csv
   python scripts/44_rave_eval.py $S --sheet --n 50                # 자연 확인용 목록 (점수 없음)
   python scripts/15_review_stats.py $S --check-csv <1차본 CSV>    # 자연 1차본 (Y 75 · N 113 · U 12)
   python scripts/15_review_stats.py $S --check-csv <최종본 CSV>   # 최종본 (Y 84 · N 106 · U 10), 논문 숫자
   ```
3. test (12/14, 동결 뒤 한 번): `run_chain.sh mon` → `run_v1b.sh test` → `45 --split test` → `44 --split test`.

## 0. 12/8 밤 갱신 (이 절이 아래 일정보다 우선)

- 금요일 체인은 이미 끝났다(주 M4 = M4, val 0.6662 대 M4-late 0.6642, 사전 등록 12절).
- **액체 v2** (사전 등록 14절): 12/8 밤 `nohup bash scripts/run_v2.sh val >> work_v2/chain.log 2>&1 &`로 시작. 서버에 tmux가 없어 nohup으로 돌린다. 끝나면 `work_v2/results/v2_adoption.csv`로 채택 여부 확인.
- **사람 확인 200개 세밀 평가** (사전 등록 15절): train/val 완료(12/8). test 부분은 동결 뒤.
- **12/14(월) 시험 후, 순서대로**: `run_chain.sh mon`(v1 test 1회) → `run_v2.sh test`(v2 test 1회) → `33_human_subset.py --split test` → `31_scale_stats.py --include-test`(v2 채택 시 v2 폴더 기준) → 공개용 임계값: `mkdir -p release && cp <주 설정 폴더>/calib/thresholds_mat.pkl <주 설정 폴더>/results/rule_settings.csv release/` 후 `git add -f release/` (README "Testing on unseen data"와 보고서 부록이 이 파일을 쓴다).
- **보고서 마감(12/20) 전에 할 것** (발표 12/16에는 없이 하고 "진행 중"으로 말한다):
  - ⑥ 외부 판정기: dev 점검 → 설정 고정 → test 1회 (`GPU=1 bash scripts/run_external.sh dev`, 그다음 `test`). 12/17–18.
  - ⑤ 측정 스트레스 테스트(`13_stress_test.py`, CN val 영상만 쓰므로 test 규칙과 무관): 12/18–19.
  - 둘 다 논문 자리(표 2의 외부 판정기 행, 부록 표 6)는 남겨 둔다. 12/20까지 못 끝내면 자리를 지우고 한계에 한 줄 적는다.
- **팀 기여(Team Contribution)는 보고서 필수 항목**이다. 논문에 초안이 있고, 두 사람이 확인해 확정한다.

## 1. 일정

| 날짜 | 혜진 | 자연 | Claude | 상태 |
|---|---|---|---|---|
| 12/7 | 시험 실행(08→10, val), 명사 표 검토, 16개 영상 수위 표시(완료: 44창 사용) | 라벨 200 | 측정 보강 M1–M4(스위치), 비교·채택 스크립트(24·27), θ 진단(25), 등록 분석(26, G1–G9), 체인(run_chain.sh) | 완료 |
| 12/8 | 논문 구조 결정, push | — | 사전 등록 10절, 논문 재구성, E5 범위·시점 오차, Consistent/Unknown, 근거 깔때기, 결과 그림(29), teaser 후보(30), 외부 판정기(28, run_external.sh) | 완료 |
| 12/8–10 | **서버 작업 없음** (시험 준비) | 라벨 200 → CSV 전달 | 라벨 200 들어오면 15 실행 명령 정리 | |
| **12/11(금) 시험 후** | `git pull` → `bash scripts/run_chain.sh fri` 한 줄 (밤새 돎) | — | — | |
| 12/12–13 | 쉼 (원하면 `tail work/chain.log` 30초 확인만) | — | — | |
| **12/14(월) 시험 후** | chain.log 확인 → val 표(registered_auroc_val_cf.csv)·θ 진단 확인 → 문제 없으면 `bash scripts/run_chain.sh mon` (동결 → **test 1회**) | 결과 검토 | 결과 표·그림 | |
| 12/15(화) | 분석(13·14·17·19), 리허설 | 리허설 | 슬라이드·표 | |
| **12/16(수)** | **발표** | **발표** | — | |
| 12/17–19 | 재질별 특징 제거 절제, 쓰지 않은 장면 사람 기준 검증, 실패 원인 코딩, README 재현 확인 | 같이 | 보고서 | |
| **12/20** | 최종 조판 → **제출** | 같이 | — | |

### 금요일 체인이 하는 일 (`scripts/run_chain.sh fri`, 단계마다 `work/chain/<단계>.done`)
1. tests → 2. **27 측정 채택**(16개 영상만 다시 재서 M4 기본 → M1 → M3 → M2 순서로 하나씩, 7.1 기준 기계 적용) → 3. 기존 `series`를 `series_v3`로 보관 → 4. 전체 재측정(채택한 스위치) → 5. 05b `--redo` → 6. 06 주 θ + 보조 θ(CN+HN) → 7. 25 θ 진단 → 8. 07 규칙 → 9. 08 특징(+캡션) → 10. 10 융합(e3, 교차 특징, 3시드, 전 모델 + M0+Liq·M0+Mat4·M4-focal; e4 특징이 있으면 e4도) → 11. 26 val 분석.
- 실패하면 거기서 멈춘다. 고친 뒤 같은 명령을 다시 치면 끝난 단계는 건너뛴다.
- 창 끝 중앙값은 자동 채택하지 않는다. 월요일에 25 결과(θ > 1 여부, 튀는 값 비율, 실제 변화 보존)를 보고 사람이 정한다. 채택하면 07부터 다시 돈다.

금요일 체인에는 12/8에 **24 수위 대 사람 비교(최종 측정, 그림 3a)**가 추가됐다. 체인을 건 뒤 **다른 tmux 창**에서 외부 판정기를 설치하고 val 20개로 점검한다(`docs/EXTERNAL_JUDGES.md`, `GPU=1 bash scripts/run_external.sh dev`). 점검을 통과한 판정기만 `work/external/ready_<이름>`이 생긴다.

### 월요일 체인 (`scripts/run_chain.sh mon`)
17 정답 사건(test) → 26 `--freeze 1214`(모든 출력 + 해시 목록) → 11 test 1회(**E5 포함, `--require-e5`**: 정답 파일이 비었거나 E5가 없으면 실패로 멈춤) → E5 확인 → 26 test → 18 민감도(최소 장면 10/50, α 0.005/0.05) → 29 결과 그림(그림 3, 패널 a–d) → 30 teaser 후보. 끝나면 외부 판정기 test를 따로 돈다(`GPU=1 bash scripts/run_external.sh test`).

## 2. 실험

### 2.1 12/11 전 (train·val만)
- 사람 기준 수위 16개 영상 → 세 지표(회수율, 엉터리 출력률, Δ 오차)로 보강 채택
- θ 진단(잔차 상위 창) → 창 끝 중앙값은 확인될 때만
- 시험 실행(지금 측정값으로 07→08→10, val)

### 2.2 12/14 test 1회 (동결한 설정 전부 한꺼번에)
- **주 결과: M0 vs M4 E3 AUROC** (과제 필수), E1·E2·E4, 3시드 평균·표준편차, 원본 장면 짝지은 부트스트랩 구간
- 규칙: R-agn → R-mat-obs → R-mat → R-full, R-pvb, R-pvb-cal
- 대조군: M0+Raw-q⁺, M0+Raw-q, M0+Cap, M0+Qual, M0+액체 1칸(주), M0+재질 4칸(보조)
- 학습 쪽 절제: M4 손실 focal 대 BCE (`M4-focal`, 사전 등록 8절)
- 보조 θ(CN+HN) 결과를 E1–E4 각각
- 민감도: 최소 장면 10/20/50, α 0.005/0.05

### 2.3 12/14–15 분석 (사전 등록, 모두 싣기; 26이 val·test 모두 만든다)
- 단계별 적용률(전체 → 추적 → 재질 관측 → θ 있음 → 후보)
- 판정 가능 영상에서 M0·M4 같은 집합 비교(양성·음성 수, 한 클래스면 산출 불가)
- 재료별 AUROC, 액체 있음/없음 층별, risk–coverage·AURC
- E5 일대일 대응(시간 / +패턴 / +물체), 조작 시험(RGB 재실행 vs 저장 결과 변경 구분)

### 2.4 12/17–20
- 재질별 특징 제거 절제(강체 제외 / 액체 제외)
- 기능별 절제(재측정 필요, 시간이 되면)
- 붓기 감지 개선(탐색으로 표시)

## 3. 코드에 아직 없는 것 (Claude)

| # | 항목 | 마감 |
|---|---|---|
| M1 | 명사 표 재질(CLIP은 액체를 주지 않음) `measure.material_source` | 완료 12/7 |
| M2 | 관측 가능성(MoGe 시점·얕은 용기·벽 너머 액체·수면선 길이) `measure.observability` | 완료 12/7 |
| M3 | 깊이 가림(앞에 있을 때만, 받치는 면 제외, 손은 수면선을 가릴 때만) `measure.occlusion_depth` | 완료 12/7 |
| M4 | 수위 채널 표시 저장, 두 끝 채널이 다르면 Unknown `measure.level_channel_split` | 완료 12/7 |
| M5 | 창 목록 추출 + 창 표시 도구 + 세 지표 비교(24) + 채택(27) | 완료 12/7 |
| M6 | CN-train 잔차 상위 창 출력, 장면 하나씩 빼고 θ, 창 끝 중앙값 점검(25) | 완료 12/7 |
| G1 | 보조 θ(CN+HN, 같은 최소 규칙) — 06 `--secondary`, 07 `R-full-cnhn` | 완료 12/7 |
| G2 | M0+액체 1칸·재질 4칸(08·10·11), 액체 표시만의 AUROC(26) | 완료 12/7 |
| G3 | 재료별 AUROC — 26 | 완료 12/7 |
| G4 | 판정 가능 영상 같은 집합 M0·M4 — 26 | 완료 12/7 |
| G5 | 액체 있음/없음 층별 — 26 | 완료 12/7 |
| G6 | AURC, 단계별 적용률 — 26 | 완료 12/7 |
| G7 | 라벨 200 가중 정확도·κ, 불확실 수·오류 방향 — 15 | 완료 12/7 (자연 CSV 오면 실행) |
| G8 | 최소 장면 10/20/50, α 0.005/0.05 — 18 기본값 | 완료 12/7 |
| G9 | 출력 전부 저장(26 `--freeze`, 해시 목록) | 완료 12/7 |
| L1 | 재질별 특징 제거(08 재질 필터) | 12/17 |
| X1 | 결과 표를 논문 LaTeX로 옮기는 스크립트(선택) | 12/14 |
| X2 | `data/physion_eval_splits.csv` 생성(23번)과 커밋 | 완료 |
| X3 | 처음 보는 영상 실행법: test 영상 ID 몇 개, 동결 보정값·융합 가중치 배포 방법 (M22) | 12/19 |

## 4. 확정한 결정 (12/7)
- 자연 쪽 대조 검수(M01–M34) 반영: R-agn α 예외 등록, focal 대 BCE 추가, M0 대 M4를 주 비교로, 계획에 없는 실험 삭제 (사전 등록 8절)
- 측정 마감·채택 12/11, test 12/14(12/7 밤 일정 변경), 발표 12/16, 기능별 절제는 보고서로
- 용기 속 액체: 주 결과는 최소 규칙(20장면·300창) 유지, 미달이면 존재 검사만. 보조 θ(CN+HN) 등록
- 판정 정의: θ는 𝒜 안, 후보 r > 0 (논문 식 4)
- V6: 유입 근거·수위 관측·δ_min이 모두 있을 때만, 없으면 "미지원"
- α = 0.01 고정, val로 정하는 것은 τ_C·τ_video
- 액체 대조군: 1칸 주, 4칸 보조
