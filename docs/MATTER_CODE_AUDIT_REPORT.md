# MATTER Pilot — Scientific Code Audit Report

- 대상 커밋: `mcguiver909/matter@4af0d4a` (2026-12-12 03:03:56, "pilot: context vector (SAM/MoGe/RAFT/recheck), models, scripts 61-67, plans")
- 작성: 2026-12-12, Claude (독립 검수; 이 코드를 작성한 세션과 별개)
- 범위: `matter/context.py`, `matter/pilot.py`, `scripts/61–67`, `scripts/45_m0_sliding.py`, raw cache를 만드는 `matter/pipeline.py`·`perception/{sam3_tracker,linking,flow,geometry}.py`, `scripts/09_train_videomae.py`(VideoMAE 학습 범위), `tests/test_context.py`·`tests/test_pilot.py`, 문서 v3·v3.1·`MATTER_PILOT_EXECUTION_PLAN.md`(§10·§11 포함)·`PLAN_1212.md`
- 검수용 산출물(저장소 코드는 수정하지 않음): `test_audit_pilot.py`(28개 테스트), `audit_smoke_checks.py`(서버용 읽기 전용 점검)
- **하지 않은 것**: 서버 raw cache와 실제 데이터 실행(접근 불가). 실제 데이터 관련 항목은 모두 **미확인**으로 적었습니다. 전문가 문장(`statements_llm.pkl`)과 test 결과는 열지 않았습니다.
- **test 정보 노출 기록**: 저장소의 `data/physion_eval_splits.csv`에는 test 영상의 subset(P/HN/CN) 열이 들어 있습니다. 열 이름을 확인하다가 test CN 영상 2행이 출력되었습니다. 그 뒤의 집계는 `split != test` 행 또는 split·scene 열만 사용했습니다(I-25).

표기: **확인됨** = 코드 또는 재현 테스트로 확인 / **의심** = 코드상 가능성이 높지만 실제 데이터에서 크기 미확인 / **미확인** = 검증하지 못함.

---

## 0. 요약

| 항목 | 결론 |
|---|---|
| 최종 판정 | **CONDITIONAL GO**: P0 2건과 평가 관련 P1 일부를 고치고 smoke 점검을 통과한 뒤 전체 파일럿 실행 |
| 테스트 187개 | 직접 실행해서 187 passed(7분 9초)를 확인했습니다. 다만 pilot 경로(`context.py`·`pilot.py`)를 검사하는 테스트는 **5개**이고, scripts 61–67을 실행하는 테스트는 **0개**입니다. 나머지 182개는 이전 규칙 엔진·측정 코드용입니다. |
| 검수 테스트 28개 | 문제 재현 15개 실패(= 문제 확인), 정상 동작 확인 13개 통과 |
| P0 | 2건: RAFT 특징 시간 단위 오류(I-01), VideoMAE(M2/M4) in-sample 누수 + 실행 불가(I-02) |
| P1 | 19건(라벨 중복, normal(P) 혼입, τ in-sample, 신뢰도 r의 역상관, 분모 오류, roundtrip 검증 무효, 사람 시트 블라인드 등) |
| P2 | 8건 |
| Research concern | 6건 |
| 평가 방식 | 현재 핵심 평가는 **True-oracle가 아니라 Candidate-conditioned verification**입니다. 자동 후보가 없는 전문가 사건은 핵심 AUROC에서 빠집니다(§4.3). |

---

## 1. 계획서와 실제 코드의 일치 여부

### 1.1 문서 간 변경과 코드의 상태 (최신 합의 = v3.1 + 실행계획 §10·§11 우선)

| 주제 | v3 (02:40) | v3.1 / 실행계획 (03:00–03:20) | 실제 코드 (`4af0d4a`) | 판정 |
|---|---|---|---|---|
| 최종 판정기 | CN 밀도 p(C\|explained) | 학습 헤드(logistic → MLP), 밀도는 비교군 | 둘 다 구현. 그런데 **65의 Go/No-Go G-C·G-D·G-E가 `shrink_gauss` 기준** | 불일치(I-16) |
| 후보 임계값 | "후보 생성에 임계 없음" | (언급 없음) | 임계값 다수 존재(§4.1) | 불일치(문서화 필요) |
| 시작·끝 censoring | 트랙 시작(첫 프레임)·끝은 후보 아님 | — | 0.25 s 뒤 처음 잡힌 트랙은 **A 후보가 됨**. 끝 부근 D는 후보로 남고 censoring 비트 없음 | 부분 불일치 |
| 정체성 재연결 | `merged_from`의 DINO 재연결 | — | `merged_from`은 쓰지 않음. `link_score < 1`을 사용하고 의미도 다름(I-05) | 불일치 |
| RAFT | C에 없음 | v3.1 #5 "raft absent" ↔ 실행계획 §10 "RAFT 추가(완료)" | **4개 특징 + `flow_missing` 포함** | v3.1 문서끼리 충돌. 코드는 §10을 따름 |
| DINO | P1 | 없음 | 없음(raw에 임베딩 미저장 확인) | 일치 |
| 특징 수 | ≈30 | "35 특징 + 결측 비트", 보고 S12/T7/R9/I7 | FEATURES 40열 = **비결측 35 + 결측 비트 5**; 군별 열 S14/T10/R9/I7 | 보고 숫자는 RAFT 이전 구성(§3.0) |
| 밀도·이력 모델 학습 데이터 | CN train만 | CN만 | **label=='normal' 전체(P/HN의 normal 포함)** | 불일치(I-07) |
| v2_cvp | CN 스텝 | CN 스텝 | **train 영상 전체의 스텝** | 불일치(I-07) |
| τ | OOF로 결정 후 재학습 | fold-train CN | fold-train CN **in-sample 점수** | 실행계획과는 일치, v3와 불일치, 보정 문제(I-08) |
| M2/M4 | — | 45 `--split dev --all`, 없으면 N/A | 45가 `--split dev`를 **거부**. 결과 없으면 64가 N/A 처리 | 실행 불가(I-02) |
| Smoke 표본 | — | `--limit 60`은 subset×생성기×장면을 섞음 | 실제로는 **생성기 1개(Hailuo 2.3)만** 뽑힘 | 불일치(I-19) |
| 셔플 통제 | 같은 유형·같은 트랙 길이 구간 | kind×생성기 층 | kind×생성기 | 실행계획과 일치 |
| 사람 시트 | — | 독립 평가(66) | 시트에 stratum/subset/휴리스틱 원인 열 노출, 이중 주석 배정 없음 | 불일치(I-17) |
| MLP attribution | — | P1(IG/SHAP) | 67 docstring은 "MLP integrated-gradients"라고 하지만 **미구현** | 문서 과대(I-18) |

### 1.2 전체 실행 경로

| 단계 | 코드 | 입력 → 출력 (shape) | 예외 처리 | 계획 대비 |
|---|---|---|---|---|
| Raw cache | `pipeline.perceive` (04) | 영상 → `work/raw/<vid>.pkl.gz`: `tracks`[{prompt, obj_id, area[T], box[T,4] xywh 정규화, masks{t: bool[H/4,W/4]}, link_score[T], c_trk…}], `recheck{(obj_id, 'vanish'/'appear', frame): prob}`, `frame_idx` S_idx(4 fps + 사건 주변 dense, **dense 최대 40프레임**), `points`[len S][G,3] f16, `valid`, `flows`[len S−1][G,2] f16(기하 격자 px/기하 스텝), `fps`, `n_native` | SAM 8 fps로 돌리고 결과를 원래 프레임에 유지(hold); 마스크 < 0.0005 버림; recheck는 **영상당 8회** | DINO 임베딩 미저장 |
| State | `context.py` 안에서 즉석 계산 | 가시성 v = area ≥ 0.001 (트랙별 [T] bool) | 마스크 없음 → `[]` | 별도 state 파일(56) 없음 |
| Candidate | `candidates_and_context` | judged 트랙의 run → D(run 끝 e<T), R(D gap 안에서 겹침 해제), A(run 시작 s > 0.25 s) | box NaN이면 건너뜀 | §4.1 임계 |
| Context C | 같은 함수 안의 `context()` | 후보당 dict 40특징 | 결측 → 0 + 비트(5개); 해당 없음 → 0(비트 없음) | §3 |
| Label | `match_gt`, `gt_all_patterns` | LLM 'yes' + V1/V2 문장 → (t0, t1, pats, nouns); 후보 → violation/unknown/normal | 명사 없음 → 아무 물체나 매칭 | §4.2 |
| Scene split | 64 `scene_folds` | `scene` 5 fold(seed 0) | fold 겹침 assert | 확인됨: scene = 원본 클립(2,269개, 1:1), split 간 겹침 0, 같은 scene의 생성기는 같은 fold |
| Training | `PilotModel.fit` | fold-train 후보 → 모델 | — | §7 |
| Scoring | `PilotModel.score` | 후보 → 점수[n] | — | §7 |
| Evaluation | `candidate_metrics`, `event_metrics`, `selective_metrics`, `scene_bootstrap` | fold-val 점수 → models.csv, ablation.csv, bootstrap.csv | — | §9–10 |
| Checkpoint | `PilotModel.save/load` (64 `fit_score`에서 **실제 호출 확인**) | `training_logs/<model>/fold_k/seed_s/best_checkpoint.joblib` | — | §8 |
| Report | 65 | CSV → `MATTER_PILOT_RESULTS.md` | 없는 입력은 "not run" | I-16 |
| Human sheet | 63 → 66 | 후보 → sheet CSV → human_eval.md | — | I-17 |
| Visualization | 67 | raw + 영상 + checkpoint → PNG/JSON/MP4 | — | I-18 |

---

## 2. Raw cache와 실제 데이터 해석

| 항목 | 코드로 확인한 내용 | 상태 |
|---|---|---|
| Schema·버전 | 61이 키 존재 여부를 셉니다. 버전 필드는 없고 `freeze_check` 해시는 추출 설정에만 걸립니다. | 실제 raw 미확인 |
| 합성 raw = 실제 raw 구조? | 테스트의 합성 raw는 `pipeline.perceive`의 키·shape와 같습니다(masks 1/4 해상도, box 정규화 xywh, flows 기하 격자). 다만 **합성 raw는 S_idx 간격이 균일**해서 실제의 dense/base 혼합을 재현하지 못합니다. 그래서 I-01이 기존 테스트에서 드러나지 않았습니다. | 부분 확인 |
| Video/Scene/Generator ID | scene = 원본 클립(1:1), generator = `model` 열 | 확인됨 |
| duration·FPS·frame↔time | 시간 = native 프레임 / fps. SAM은 8 fps로 돌고 결과를 stride만큼 유지 → 가시성·box 변화가 **약 1/8 s 단위 계단** | 확인됨(코드) |
| 좌표 | 마스크 1/4, 기하 격자 GEO_SCALE 0.5, flow는 기하 격자 px로 재조정됨(`fscale`) | 확인됨 |
| Depth | MoGe-3 `points[...,2]` = OpenCV 카메라 z(앞쪽 +). `(d_obj − d_occ)/d_obj > 0.03` → 가림체가 앞. **부호 방향은 맞음**. 다만 d_obj와 d_occ를 **서로 다른 프레임**에서 재므로 프레임별 스케일 차이가 섞임(R-4) | 확인됨/의심 |
| Optical flow | `flows[i]` = S_idx[i] → S_idx[i+1], (dx, dy) 기하 격자 px. **간격이 1~7 프레임으로 바뀌는데 시간 정규화가 틀림**(I-01) | 확인됨 |
| Track ID / `merged_from` | `merged_from` = 이 트랙에 합쳐진 obj_id 목록. `link_score` = 합쳐진 **뒤 트랙 전체 프레임**에 기록, IoU가 1이면 1.0 | 확인됨(I-05) |
| Recheck | 키 = (obj_id, kind, frame). frame은 `area > 0` run 기준인데 context는 `area ≥ 0.001` run 기준 → 키 불일치. 영상당 8회 예산. 값은 crop 안 **같은 명사 아무 instance**의 검출 확률 | 확인됨(I-03) |
| Link score 계산 | `min(max(IoU, 1 − Δpos), DINO cos)`, DINO 끝점 임베딩은 link 때만 쓰고 저장하지 않음 | 확인됨 |
| 누락 cache·부분 처리 | 62는 raw 없는 영상을 건너뛰고 수만 출력. 부분 키(`flows` 없음 등)는 결측 비트로 처리 | 확인됨 |
| NaN/Inf·빈 마스크·빈 트랙 | box NaN → 해당 후보 건너뜀; 마스크 < 10/4 px → depth/flow 결측; 트랙 없음 → 후보 0 | 확인됨. 실제 raw NaN 수는 미확인 → smoke A |
| 없는 값을 가정하는 코드 | DINO 특징을 계산했다고 주장하는 코드는 없음. 67도 "DINO: N/A" 표시 | 확인됨 |
| RAFT/DINO를 박스·동일 명사로 대체 기록 | RAFT는 실제 flow를 사용(I-01 별도). 정체성 특징은 SAM 동일 명사 트랙이고 이름도 그렇게 붙어 있음. 다만 `relinked_near`는 DINO 재연결 "사건"을 뜻하지 않음(I-05) | 확인됨 |

---

## 3. Physical Context Vector 전수 검수

### 3.0 차원

- `FEATURES` 40열 = 비결측 특징 **35** + 결측 비트 **5**(`depth_missing, occluder_missing, reseg_missing, hand_missing, flow_missing`)
- 군별 열 수(비트 포함): Spatial **14**(12+2) / Temporal **10**(8+2) / Relational **9**(8+1) / Identity **7**. 보고받은 S12/T7/R9/I7(=35, 비트 4개 포함)은 RAFT 추가 **이전** 구성입니다.
- 모델 입력 차원: `supervised`/`mlp`/밀도 3종 **40**, `supervised_plus_vm` 42, `history_only` 4, `missing_only` 5, `type_len_only` 5, `v2_cvp` 8(스텝 특징)
- `kind`(D/A/R)는 `supervised`·`mlp` 입력에 **없습니다**. 유형은 R의 `returns_post ≡ 0`, A의 pre 특징 0 같은 패턴으로만 간접적으로 드러납니다.

### 3.1 40열 표

공통 표기: loc = 기준 프레임 ref_t의 대상 마스크(D/R: 마지막으로 보인 e−1, A: 처음 보인 s). pre = [ref_t − 1 s, ref_t](A는 [t − 1 s, t)). post = [t, t + 1 s). 코드 위치 = `matter/context.py` 행 번호.

| # | Feature | Group | Source | Formula | Physical meaning | Input frames | Range | Missing handling | Code | Potential failure |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | ov_at | S | SAM | cover(loc, ∪다른 모든 마스크 at t) (A: t−1) | 마지막 위치가 덮였는가 | t | [0,1] | 다른 트랙 없으면 0 | 152 | **2D 겹침 ≠ 가림**. 같은 물체의 중복 트랙·용기·바닥면도 "가림체"(I-06) |
| 2 | ov_hand_at | S | SAM(hand) | cover(loc, ∪손) | 손이 덮었는가 | t | [0,1] | 손 트랙 없음 → 0 (+hand_missing) | 153 | 2D |
| 3 | ov_trend_pre | S | SAM | pre 구간 ov의 기울기 × 길이 | 가림이 형성되는 과정 | pre | ≈[−1,1] | 3점 미만 → 0 | 154 | A의 pre는 등장 이전(대상 없음) |
| 4 | ov_post_mean | S | SAM | post 평균 ov | 위치가 계속 덮여 있는가 | post | [0,1] | 0 | 156 | 끝 부근 post 잘림 |
| 5 | free_post | S | SAM | post 중 ov < 0.1인 프레임 비율 | 다시 보일 수 있었는가 | post | [0,1] | 0 | 157 | **"안 덮임" ≠ "관측 가능"**(화면 밖, 카메라 이동) |
| 6 | border_dist | S | SAM box | box에서 가장 가까운 테두리까지 거리 | 화면 가장자리 | ref_t | [0,0.5] | — | 158 | — |
| 7 | outward_motion | S | SAM box | pre 동안 중심이 가장 가까운 테두리 쪽으로 이동한 거리(정규화, 창 전체 기준) | 밖으로 나가는 중 | pre | ℝ | 점 2개 미만 → 0, **비트 없음** | 160–165 | A는 항상 0. 카메라 이동 보정 없음 |
| 8 | occ3d_front | S | MoGe+SAM | 1[(d_obj − d_occ)/d_obj > 0.03] | 가림체가 더 가까움 | g_unocc / t | {0,1} | depth 결측 → 0 | 195 | 프레임 간 깊이 스케일(R-4) |
| 9 | occ3d_depth_diff | S | MoGe+SAM | (d_obj − d_occ)/d_obj | 상대 깊이 차 | 같음 | ℝ | 0 | 194 | 같음 |
| 10 | occluder_approach | S | SAM box | 가림체 중심과 대상 중심 거리의 감소율 | 가림체가 다가옴 | pre | ℝ(정규화/s) | 0 | 197–201 | 가림체 움직임만 봄(대상 쪽 움직임은 #14) |
| 11 | depth_missing | S(bit) | MoGe | 두 깊이 중 하나라도 없으면 1 | — | — | {0,1} | — | 177, 193 | **가림체가 없으면 항상 1** → "MoGe 결측"이 아니라 "가림체 없음" |
| 12 | occluder_missing | S(bit) | SAM | 겹치는 다른 마스크 없음 | — | t | {0,1} | — | 176 | 설명 없는 사라짐의 **신호 자체**인데 결측 비트·신뢰도로 쓰임(I-09) |
| 13 | flow_out_pre | S | RAFT | 대상 평균 flow의 바깥쪽 성분 / G_w | 밖으로 이동 | g_unocc의 기하 1스텝 | ℝ / 스텝 | 0 + flow_missing | 214–216 | **스텝 단위**(I-01), 카메라 미보정 |
| 14 | rel_flow_occ | S | RAFT | (가림체 flow − 대상 flow)·(가림체→대상 방향) / G_w | 상대 접근(정지 가림체 쪽으로 대상이 가는 경우 포함) | g_unocc 스텝, 가림체 마스크는 **t 시점** | ℝ / 스텝 | 0 | 217–226 | flow와 마스크의 시점이 다름; 스텝 단위(I-01) |
| 15 | speed_pre | T | SAM box | 보이는 pre 프레임의 \|Δ중심\|·fps 평균 | 사건 전 속도 | pre | ≥0 | 0 | 166 | gap을 건넌 차분도 1프레임으로 계산; x·y 정규화가 달라 비등방; SAM 유지 프레임 |
| 16 | run_len_pre | T | SAM | ref_t가 속한 보이는 run 길이(s) | 얼마나 오래 보였나 | **run 전체(창 밖 포함)** | ≥0 | — | 228–231 | **A에서는 등장 이후 run**(post 정보) |
| 17 | gap_len | T | SAM | 부재 run 길이(s) | 부재 시간 | gap 전체, 끝까지 | ≥0 | — | 232 | 마지막 gap = 영상 끝까지 남은 시간(암묵적 censoring) |
| 18 | returns_post | T | SAM | 1[post 안에 다시 보임] | 1 s 안 복귀 | post | {0,1} | A: 0 | 233–238 | **R은 생성 조건상 항상 0**; 끝 부근은 잘린 창 |
| 19 | t_return | T | SAM | (복귀 − t)/fps, 없으면 1 s | 복귀 시간 | post | [0,1] | A: 0 | 236 | 같음 |
| 20 | reseg_max | T | SAM recheck | crop 재분할 최대 검출 확률 | 그 자리에 아직 있는가(추적 실패) | 확인 창 | [0,1] | 결측 → 0.5 + 비트 | 239–242 | 키 불일치(I-03); 예산 8; crop 안 **아무 같은 명사 instance** |
| 21 | reseg_missing | T(bit) | | | | | {0,1} | — | 241 | 예산·순서로 결정됨(관측 실패가 아님) |
| 22 | flow_mag_pre | T | RAFT | \|대상 평균 flow\| / G_w · fps / **(S_idx[1] − S_idx[0])** | flow 기반 속도 | g_unocc 스텝 | ≥0 | 0 | 212 | **실제 스텝이 아닌 첫 스텝으로 나눔**(I-01, 재현: 2배 차이); A에서는 등장 후 |
| 23 | cam_flow | T | RAFT | 전체 화면 \|flow\| 중앙값 / G_w | 카메라·전역 움직임 | 1스텝 | ≥0 / 스텝 | 0 | 213 | 스텝 단위(재현: 4배 차이); 움직이는 물체 포함 |
| 24 | flow_missing | T(bit) | RAFT | 6프레임 안에 flow 없음 또는 마스크 < 4 px | — | — | {0,1} | — | 204, 211 | — |
| 25 | hand_ov_pre | R | SAM | 보이는 pre 동안 cover(대상, ∪손) 평균 | 손 영역 안 | pre | [0,1] | 0 | 245–246 | 2D; 들림과 구분 못 함 |
| 26 | hand_ov_post | R | SAM | post 동안 cover(loc, ∪손) 평균 | 사건 뒤 손이 그 자리에 | post | [0,1] | 0 | 247–248 | — |
| 27 | comotion | R | SAM box | 대상과 가장 가까운 손 중심의 (dx, dy) 상관 | 들림 vs 가려짐 | pre 중 둘 다 보인 프레임 ≥ 4 | [−1,1] | 0, **비트 없음** | 250–264 | **카메라 pan에서 0.63**(재현); 실제 갱신 ≈ 8회/s; 손 없음 = 상관 없음 = 0 |
| 28 | inside_hand_pre | R | SAM box | 대상 중심이 가장 가까운 손 box 안 | 손에 있음 | ref_t | {0,1} | 0 | 258 | 2D box 포함 |
| 29 | hand_leaves_post | R | SAM | t에 손이 덮음(>0.3) → post에 떠남(<0.1) | 놓고 감 | post | {0,1} | 0 | 249 | — |
| 30 | container_pre | R | SAM box | 대상 중심이 CONTAINERS box 안 | 용기 안 | ref_t | {0,1} | 0 | 266–272 | **2D box 포함 ≠ 용기 내부 진입** |
| 31 | container_vis_post | R | SAM | 그 용기가 post에 보임 | — | post | {0,1} | 0 | 273 | — |
| 32 | stream_present | R | SAM | 창 안에 "stream of liquid" 트랙 | 붓는 중 | 창 | {0,1} | 0 | 275 | 영상 단위에 가까움 |
| 33 | hand_missing | R(bit) | SAM | **영상 전체에** 손 트랙 없음 | — | 영상 | {0,1} | — | 244 | 후보 단위 관측 가능성이 아니라 영상 속성(I-09) |
| 34 | same_noun_start_post | I | SAM | 다른 같은 명사 트랙이 post에 시작 | 다른 곳 재등장 / ID 전환 | post | {0,1} | 0 | 277–284 | **같은 명사 ≠ 같은 물체**; A는 항상 0 |
| 35 | same_noun_start_dist | I | SAM | 위 트랙 시작점까지 최소 거리 | 얼마나 떨어져 재등장 | post | [0,~1.4] | 없으면 1.0 | 284 | 1.0이 "없음"과 "멀리"를 섞음 |
| 36 | same_noun_overlap_gap | I | SAM | gap 처음 1 s 안 같은 명사 마스크가 loc를 >0.3 덮음 | 같은 자리 재검출(트랙 분리) | gap | {0,1} | 0 | 285 | — |
| 37 | relinked_near | I | link(IoU+위치+DINO, link 시점) | [t−2, t+2]에서 min link_score < 1 | 재연결 사건 | ±2프레임 | {0,1} | 0 | 286–287 | **합쳐진 구간 전체에서 1**, IoU=1이면 0(I-05). DINO 외관 재식별 "특징"이 아님 |
| 38 | n_same_noun_alive | I | SAM | t에 보이는 다른 같은 명사 트랙 수 | 인스턴스 모호성 | t | ≥0 | — | 288 | — |
| 39 | area_ref | I | SAM | ref_t 면적 비율 | 크기 | ref_t | (0,1] | — | 289 | 정체성이 아니라 크기 |
| 40 | size_ratio_first | I | SAM | A: 첫 면적 / run 중앙값, D/R: 1 | 부분 등장 | run | ≥0 | D/R은 상수 1 | 290–294 | — |

### 3.2 질문별 판정

**Spatial**
- depth ordering 반대 구현? **아님**(z 앞쪽 +, d_obj > d_occ → 가림체 앞). 확인됨.
- 2D overlap을 3D occlusion으로 간주? `ov_at`·`cause_label`·`rule_v1b`가 그렇게 씁니다. 3D 근거는 `occ3d_*`뿐입니다. **확인됨(설계상)**.
- 대상 자체가 가림체에 포함? 같은 트랙은 빠지지만 **같은 물체의 중복 트랙은 가림체가 됩니다**(재현: ov_at = 1). I-06.
- 가려진 대상의 깊이를 가림체 깊이로 대체? 마지막 8개 기하 프레임 안에서 덮임 < 0.2인 프레임을 찾아 피합니다. 못 찾으면 ref_t의 보이는 마스크 부분을 씁니다. **대체하지 않음**(확인됨).
- 정지 가림체 뒤로 이동? `rel_flow_occ`가 상대 성분을 봅니다(합성 테스트 통과). `occluder_approach`는 가림체 이동만 봅니다. 다만 I-01의 단위 문제가 있습니다.
- Free-space ↔ 관측 가능성 혼동? `free_post`는 "덮이지 않음"만 잽니다. 화면 밖이나 카메라 이동은 구분하지 못합니다. **혼동 있음**(Research).

**Temporal**
- 실제 시간 단위? box 기반(`speed_pre`, `occluder_approach`)은 /s. **RAFT 3종은 스텝 단위, `flow_mag_pre`는 잘못된 스텝으로 나눔**(I-01).
- ±1 s 창? `wb = wa = round(fps)`로 맞습니다. 그러나 `run_len_pre`, `gap_len`은 창 밖 정보를 씁니다(회고 검증 정의상 허용되지만 "±1 s"라고 쓰면 안 됨).
- 영상 끝 미관측 vs 미복귀? 명시적 censoring 비트가 없습니다. `gap_len`(= 끝까지 남은 시간)으로만 간접 구분됩니다(재현 테스트 note). P2/Research.
- 초기 검출을 생성으로 해석? 0.25 s 뒤 처음 잡힌 트랙의 시작은 **A 후보**입니다. `gap_len` = s/fps와 `reseg`(appear)로만 구분됩니다. v3 §2.1("시작 censored")과 다릅니다.
- reappearance·re-segmentation의 대상·사건 대응? recheck 키 불일치(I-03), 예산 8, crop 안 같은 명사 아무 instance(동일 물체 보장 없음).

**Relational**
- hand overlap ↔ 들림 구분? `comotion`, `inside_hand_pre`, `hand_leaves_post`로 시도합니다. 모두 2D입니다.
- 카메라 움직임을 co-motion으로? **그렇습니다**(재현 0.63; `cause_label`의 "carried" 기준 0.5 초과). I-20.
- 표본 충분? 최소 4프레임. 그러나 SAM 8 fps 유지 때문에 1 s 창의 실제 독립 갱신은 약 8회이고, x·y를 이어 붙여 상관을 냅니다. **불안정**(의심).
- 2D containment를 용기 내부로 단정? `container_pre`가 box 중심 포함입니다. **단정함**(이름이 과장).

**Identity**
- 같은 명사 = 같은 물체? `same_noun_*`가 그렇게 가정합니다. 이름은 정직하지만 `cause_label`의 tracker_miss에 그대로 쓰입니다.
- 다른 위치 동일 명사 vs 재등장? `same_noun_start_dist`로 거리만 줍니다. 외관 비교는 없습니다.
- link score·recheck 의미? I-03, I-05.
- DINO 없이 외관 재식별 주장? 코드와 67은 주장하지 않습니다. 그러나 `relinked_near`를 "DINO re-link 특징"으로 읽으면 안 됩니다(link 때 DINO가 섞인 점수일 뿐이고 의미도 다름).

**"특징이 있다" ≠ "신뢰성 있게 측정한다"**: 물리량을 그 이름대로 재는 특징은 `ov_*`(2D), `border_dist`, `returns_post`/`t_return`, `gap_len`, `n_same_noun_alive`, `area_ref` 정도입니다. `occ3d_*`, `comotion`, `container_*`, `reseg_*`, `relinked_near`, RAFT 4종은 **이름보다 약하거나 다른 양**을 잽니다(위 표의 Potential failure 열).

---

## 4. Candidate와 라벨

### 4.1 후보 생성의 고정 임계값 (전부)

| 위치 | 값 | 용도 |
|---|---|---|
| `configs/default.yaml` measure.min_object_area | 0.001 | 가시성 v (context·61) |
| perception.sam3.min_area_frac | 0.0005 | raw 마스크 유지, **recheck run 기준**(I-03) |
| sam_fps | 8 | SAM 갱신 간격 |
| moge.fps / dense_window_s / max_dense_frames | 4 / ±1 s / **40** | 기하 프레임 간격(I-01) |
| max_rechecks | 8 / 영상 | reseg 결측 |
| `candidates_and_context` init_s | 0.25 s | 그 전에 시작한 run은 A 후보 아님 |
| W_b, W_a | 1 s, 1 s | 창 |
| R 생성 | gap 시작 겹침 > 0.3, 해제 < 0.1, 해제 뒤 ≥ W_a 부재 | R 후보 |
| g_unocc | 덮임 < 0.2, 최근 기하 프레임 8개 | 깊이·flow 기준 프레임 |
| geo_max_gap / geo_front_margin | 6프레임 / 0.03 | 깊이·flow 프레임 허용, 앞뒤 판정 |
| 깊이·flow 최소 픽셀 | 10 / 4 | 결측 판정 |
| free_post / hand_leaves_post | < 0.1 / >0.3 → <0.1 | 특징 |
| same_noun_overlap_gap | > 0.3 | 특징 |
| relinked_near | ±2 프레임 | 특징 |
| `match_gt` tol / unk_tol | 0.5 s / 1.0 s | 라벨 |
| `cause_label` | reseg ≥ 0.5, comotion > 0.5 & hand_ov_pre > 0.3, ov_at > 0.5, border < 0.05 | 원인 층 |
| `rule_v1b` | 0.3 / 0.05 / 0.5 / 0.5 s | M0 |
| reseg 대치값 | 0.5 | 결측 시 |

### 4.2 후보 생성 검토

| 항목 | 상태 |
|---|---|
| 실제 가시성 전이 누락 | 캡션 명사로만 추적합니다. PLAN_1212에 따르면 전문가 위반 물체의 **63%가 캡션 밖**이라 후보가 생길 수 없습니다. 61 funnel이 이 비율을 셉니다. 실제 값 미확인 |
| D/A/R 중복 | 같은 gap에서 D와 R이 둘 다 생깁니다. 다음 run 시작은 A가 됩니다. 한 사건이 후보 2~3개가 됨 |
| 같은 사건 중복 집계 | 라벨에서 **여러 개가 violation**(I-04, 재현 3개) |
| Track initialization | §3.2 Temporal 참조 |
| Track termination | e = T(끝까지 보임)만 후보에서 빠지고, 끝 직전 사라짐은 후보 |
| Visibility flickering | 병합 없음. SAM 8 fps 유지라 깜빡임은 1/8 s 단위. min_gap 규칙(이전 엔진에 있던 것) 없음 → 후보 증가 |
| 영상 시작·종료 | 시작: init_s 0.25 s; 종료: censoring 비트 없음 |
| 가림 이후 미복귀 | R 후보로 표현, `returns_post ≡ 0` |
| Unknown·censored | unknown = 전문가 시점 ±1 s 안이지만 매칭 안 됨. censored 개념은 코드에 없음 |

### 4.3 핵심 평가는 어느 쪽인가

**Candidate-conditioned verification**입니다. 실행계획 §10(a)의 이름과 같습니다. v3.1 §1의 "Core results do not depend on proposal/tracking quality"는 **코드와 맞지 않습니다**.
- 평가 집합 = 자동 후보 중 라벨이 붙은 것입니다.
- 자동 후보가 없는 전문가 사건(캡션 밖 물체, 추적 실패, 시점이 ±0.5 s 밖, 패턴 V3–V6)은 **핵심 AUROC/AP의 분모에서 빠집니다**. 이 수는 `event_metrics.candidate_recall`로만 보이는데, 그마저 후보가 0개인 영상의 사건을 분모에서 뺍니다(I-12).
- 66의 사람 평가도 63이 **자동 후보에서 뽑은** 행이라 True-oracle가 아닙니다(I-17).

### 4.4 라벨 구성

| 항목 | 코드 동작 | 판정 |
|---|---|---|
| 명사·시점·패턴 매칭 | 시점 ±0.5 s(t_c 또는 t_v), 종류(V1↔D/R, V2↔A), 명사(정확 일치 또는 동의어 그룹) | 동작 확인 |
| 명사 집합 | `statement_nouns` = 문장 안의 **모든** 어휘 명사 + LLM 물체 head. "spoon이 bowl에서 사라짐" → {spoon, bowl} → bowl 후보도 violation | 의심(과대 매칭) |
| 명사 없음 | `not nouns` → **아무 물체나** 매칭 | 확인됨(I-04) |
| 같은 명사 다른 물체 | 구분 없음 | 확인됨 |
| 전문가 사건 중복 매칭 | 일대일 매칭 없음, `gt_idx`는 시간만으로 첫 사건에 배정 | 확인됨(I-04) |
| V3–V6 문장 | GT에서 빠짐 → 그 시점 주변 후보는 **normal(P)**(unknown도 아님) | 확인됨 |
| CN-normal | CN 영상의 모든 후보. 생성 영상이라 위반이 없다는 가정 | Research |
| normal(P) | P/HN의 전문가 V1/V2 시점 ±1 s 밖 후보. **약한 라벨**이고, HN normal도 같은 이름으로 합쳐짐 | 확인됨 |
| Unknown | 학습·평가에서 빠짐(수만 보고) | 확인됨 |
| 전문가 라벨 불완전성 | LLM 추출 정확도 0.719(40문장), κ 0.39 | Research |
| normal(P)를 넣은 학습 vs 뺀 학습 | **현재 실행할 수 없습니다.** `fit`이 label=='normal'을 subset과 상관없이 씁니다. 스위치 하나가 필요합니다(I-07) | 확인됨 |

**모든 라벨(violation, CN-normal, normal(P), 휴리스틱 원인)은 weak label입니다.** 보고서와 논문에 그렇게 적어야 합니다.

---

## 5. 사람 평가 시트 (63 → 66)

| 항목 | 판정 |
|---|---|
| 모델 점수 비공개 | 점수 열 없음 ✓ |
| **블라인드** | `stratum`(violation/unknown/normal_cn/normal_p), `subset`(P/HN/CN), `generator`, `heuristic_cause_hidden` 열이 **시트에 그대로 있습니다**. stratum과 subset은 정답을 사실상 알려줍니다. "주석 전에 지우라"는 출력 문구에만 의존합니다. ✗(I-17) |
| 장면·생성기 층화 | 층화 없음. 원인×유형만 층화합니다. `--prefer-val`이면 val만 씁니다 |
| 정상 가림·이동·추적 실패·실제 위반 포함 | 원인×D/A/R 칸마다 할당합니다. 칸이 비면 무작위로 채웁니다 ✓ |
| CN 외 P/HN 정상 포함 | normal_p 25% ✓ |
| 성공 사례만 선택 | 점수를 쓰지 않으므로 아님 ✓ |
| 동일 장면 비교 | 위반 장면의 정상을 먼저 뽑음 ✓(부분) |
| 독립 주석 / 평가자 간 일치도 | 이중 주석 배정이 없습니다. 66은 같은 행이 우연히 두 번 있을 때만 일치율을 내고, κ는 계산하지 않습니다 ✗ |
| 판단 불가 기록 | `unobservable` → 제외하고 수만 셈 ✓ |
| 사람 라벨로 성능을 내는 경로 | 66이 있습니다 ✓. 65는 66 결과를 읽지 않습니다(P2) |
| OOF 사용 | 66은 64의 OOF 점수를 씁니다. 그 행의 scene을 학습하지 않은 fold 모델의 점수이므로 OOF가 맞습니다 ✓. 다만 시트 행은 **약한 라벨로 층화해 뽑은** 후보이고, 64의 학습에는 같은 dev의 다른 scene이 쓰였습니다. "독립 평가"는 라벨 출처가 독립이라는 뜻으로만 쓸 수 있습니다 |
| 휴리스틱 vs 사람 라벨 구분 | 64/65 = 휴리스틱 원인, 66 = 사람 원인. 파일이 분리되어 있습니다 ✓. 66 제목의 "True-oracle verification"은 잘못입니다 |
| 매핑 결정 | `occlusion_no_return → violation`은 연구 결정입니다. 가려진 채 계속 있을 수 있으므로 별도 보고를 권장합니다(Research) |

---

## 6. 데이터 누수

| 항목 | 결과 |
|---|---|
| Source scene 단위 분할 | scene = 원본 클립(2,269개, 클립:scene = 1:1), split 간 겹침 0 ✓ (분할 파일, test 행은 split 열만 사용) |
| 같은 scene의 다른 생성기 | 같은 fold로 묶임 ✓(검수 테스트 통과) |
| Train/val/test | 62·64가 test를 assert로 막습니다 ✓. 66·67은 62의 후보 표만 읽습니다 ✓ |
| Fold별 preprocessing | 표준화 평균·표준편차를 fold-train에서 계산 ✓(주석의 "CN-train"은 틀림: train의 라벨 있는 모든 행) |
| Missing imputation | 상수 0 / 0.5. fit하지 않음 ✓ |
| Feature selection | 없음 ✓ |
| Class weights | fold-train 비율 ✓ |
| Threshold calibration | τ = fold-train CN의 **in-sample** 점수(I-08). bootstrap의 τ는 dev 전체 OOF의 CN 점수, 즉 평가와 같은 데이터 |
| Checkpoint selection | 로지스틱: 최종 반복. MLP: fold-train 안의 inner val(scene 10%)로 early stop ✓. **outer val과 겹치지 않음** |
| Hyperparameter selection | 없음(C = 1, hidden 32 고정) ✓ |
| OOF | seed 0만 저장. 각 행은 자기 scene을 학습하지 않은 모델의 점수 ✓ |
| VideoMAE checkpoint 범위 | 45는 `wd(cfg, "videomae", "e3")`를 씁니다. 09에서 fold 없이 학습한 e3 모델은 **train split 전체로 fine-tune하고 val로 early stopping**합니다. 그래서 dev(train+val)의 모든 후보가 VideoMAE 기준 **in-sample**이고, 학습 라벨(P vs 나머지)이 위반 라벨과 강하게 상관합니다 → **M2/M4는 누수**(I-02). cross-fit fold 모델(e3_fold k)도 64의 scene fold와 fold 구성이 다릅니다 |
| 전문가 명사·시점·문장의 입력 누출 | context 특징과 모델 입력에는 들어가지 않습니다 ✓. SAM 프롬프트는 생성 캡션에서만 옵니다 ✓. 라벨 관련 열(`n_gt`, `gt_idx`, `t_c`, `t_v`, `label`, `cause`)은 FEATURES 밖 ✓ |
| 간접 지름길 | `reseg_missing`(예산 8회 → 후보가 많은 영상일수록 1), `hand_missing`·`stream_present`(영상 단위), RAFT 단위 오류(I-01) → 영상 단위 차이(P vs CN)를 실을 수 있습니다. `missing_only` 통제가 일부를 잡습니다. 실제 크기 미확인(R-1) |

---

## 7. 학습 모델과 Head

| 모델 | 입력 | 학습 데이터 | 목적함수 / 방법 | 파라미터 수 | Optimizer | 점수 의미(높을수록 위반) |
|---|---|---|---|---|---|---|
| M0 `rule_v1b` | ov_at, ov_post_mean, border, outward, reseg, run_len | 없음 | 고정 규칙. **v1b 엔진 재현이 아니라 근사** | 0 | — | 1 − 가장 강한 설명 |
| M1 `history_only` | run_len_pre, speed_pre, area_ref, n_same_noun_alive | normal 전체(CN만 아님) | 유형별 대각 Gaussian | 유형별 8 | 닫힌 해 | train-normal NLL의 ECDF 백분위 |
| M2 `videomae_window` | vm_logit, vm_missing | 지도 | L2 logistic | 3 | L-BFGS-B | logit. **실행 불가·누수**(I-02) |
| M3 `supervised` | 40 | violation vs normal(CN+P+HN) | 가중 BCE + L2(λ = 1/(C·n)) | 41 | L-BFGS-B, maxiter 500 | logit |
| M3 `mlp` | 40 | 같음, inner val 10% scene | 가중 BCE, AdamW lr 1e-2 wd 1e-3, full batch, epoch ≤ 200, patience 20 | 40·32+32+32+1 = **1,345** | AdamW | logit |
| M4 `supervised_plus_vm` | 42 | 같음 | logistic | 43 | L-BFGS-B | logit. I-02 |
| `diag_gauss` | 40 | normal 전체 | 유형별 대각 Gaussian(var + 1e-3) | 유형별 80 | 닫힌 해 | ECDF 백분위(I-14) |
| `shrink_gauss` | 40 | 같음 | Ledoit–Wolf + 1e-4 I | 유형별 860 | 닫힌 해 | 같음 |
| `gmm` | 40 | 같음 | full GMM k = 2(n ≥ 300), reg 1e-3 | 1,721 | EM(sklearn 기본 100회) | 같음. 수렴 여부 기록 안 함 |
| `v2_cvp` | 스텝 특징 8 | **train 영상 전체 스텝**(CN만 아님) | L2 logistic p(v_{t+1}) | 9 | L-BFGS-B | −log p(관측 전이). 첫 run의 A는 행이 없어 0 |
| `missing_only` | 결측 비트 5 | 지도 | logistic | 6 | L-BFGS-B | logit |
| `type_len_only` | is_D/A/R, run_len, gap_len | 지도 | logistic | 6 | L-BFGS-B | logit |

검토 결과:
- **Logistic 목적함수와 gradient**: 중앙차분 상대오차 < 1e-5(통과). logit이 클 때는 목적함수의 `log(p + 1e-9)`와 정확한 gradient `p − y`가 약 0.5% 어긋납니다(재현 note). 거의 분리되는 입력(결측 비트)에서만 의미가 있습니다. P2(I-22).
- **L2 강도**: λ = 1/(C·n), n으로 나눈 손실 → sklearn C = 1(합 손실)과 같습니다. 특징 40개 대비 정칙화가 매우 약해서 in-sample τ 문제를 키웁니다(I-08).
- **MLP**: dropout·BN이 없어 train/eval 모드 차이가 없습니다. full batch. `converged` 필드는 "early stop 발생"을 뜻합니다(이름 오류, P2). best state를 복원합니다 ✓.
- **Class weighting**: 양·음 합이 각 n/2 ✓. 가중 로지스틱의 확률은 기저율로 보정되지 않으므로 Brier/ECE는 상대 비교용입니다.
- **Score direction**: 모든 모델에서 높을수록 위반 ✓.
- **D/A/R 스케일**: 밀도 모델은 유형별 백분위로 맞춥니다 ✓. supervised/MLP는 `kind`를 입력으로 받지 않고 유형별 보정도 없습니다(Research).
- **M2/M4 N/A 처리**: 결과 파일이 없으면 모델 목록에서 빼고 65가 "NOT RUN"을 출력합니다 ✓(상수 결과를 보고하지 않음).
- **같은 학습 방식의 Visibility-only vs Full Context**: **없습니다.** M1(CN 밀도, 4특징)과 M3(지도, 40특징)은 특징과 학습 방식이 함께 다릅니다. `type_len_only`(지도, 유형+run/gap 길이)가 가장 가깝지만 M1의 특징과 다릅니다(I-21). `supervised` 학습기로 HISTORY 4특징만 쓰는 행이 필요합니다.

---

## 8. Training log와 Checkpoint

| 항목 | logistic(supervised 등) | MLP | 밀도(diag/shrink/gmm/history) | v2_cvp |
|---|---|---|---|---|
| Train loss | 반복별 objective, grad norm, param norm ✓ | epoch별 가중 objective, 비가중 BCE ✓ | train-normal NLL(유형별) ✓ | 반복별 objective ✓ |
| Validation loss | **최종 1회만**(fold-val BCE·Brier·ECE·AUROC·AP) | epoch별 inner-val BCE·AUROC ✓ | val-normal NLL ✓ | 없음(점수가 0이라 BCE 미계산) |
| 동일 기준 BCE/NLL | 지도 모델끼리 비가중 BCE ✓, 밀도는 NLL로 별도 | ✓ | ✓ | ✗ |
| Epoch·iteration·convergence | n_iter, converged, message ✓ | best/last epoch ✓ | GMM `converged_`·`n_iter_` **미기록** | ✓ |
| LR·grad norm | L-BFGS(LR 없음) | lr, grad norm ✓ | — | — |
| 가중치 저장 | coef, intercept ✓ | state dict(numpy) ✓ | mu, cov, prec, logdet, gmm ✓ | coef ✓ |
| Feature names/order·정규화 통계 | ✓ | ✓ | ✓ | ✓ |
| Config·seed·fold·split hash | config.json(model, features, seed), 학습 영상 목록 ✓. **git commit, fold scene 목록 해시, 라벨 규칙 버전, τ 없음** | 같음 | 같음 | 같음 |
| Threshold·calibration 저장 | τ는 models.csv 행에만 있고 checkpoint에는 없음 | 같음 | 백분위 표(cal) ✓ | — |
| 저장 함수가 실행 경로에서 호출되는가 | `fit_score` 안에서 모든 모델·fold·seed마다 호출 ✓. 절제용 재학습 모델은 저장하지 않음 | ✓ | ✓ | ✓ |
| **별도 프로세스 roundtrip** | 64의 roundtrip은 부모 프로세스도 **checkpoint를 load한 모델**로 점수를 냅니다. 즉 load ↔ load 비교라서 "저장 전 = 저장 후"를 검증하지 않습니다(I-13). v2_cvp·M2/M4는 제외 | | | |
| **검수에서 직접 검증** | 학습한 메모리 모델 점수 vs 새 프로세스에서 load한 checkpoint 점수: **supervised, mlp, shrink_gauss, diag_gauss, gmm, history_only, missing_only, type_len_only 8종 모두 atol 1e-6 일치**(통과) | | | v2_cvp는 미검증 |

MLP의 validation 이중 사용: early stopping은 fold-train 안의 inner val로 하고, 최종 평가는 outer fold로 합니다. **이중 사용 없음** ✓.

---

## 9. Evidence reliability와 Abstention

- 식(`pilot.evidence_reliability`, 학습 없음, 7개 항목 **동일 가중** 1/7):
  r = mean(1 − depth_missing, 1 − reseg_missing, 1 − hand_missing, 1 − flow_missing, 1 − occluder_missing, 1[n_same_noun_alive = 0], clip(run_len_pre / 0.5, 0, 1))
- 결측 비트의 실제 의미: `depth_missing`·`occluder_missing`은 **가림체가 없을 때 1**입니다. 이것은 설명 없는 사라짐(= 위반의 전형)입니다. `hand_missing`은 **영상에 손이 없을 때 1**입니다(정상 장면도 관측 실패로 처리). `reseg_missing`은 예산 8회와 키 불일치로 결정됩니다.
- 결과: 가림체 없는 사라짐 r = 0.43, 가림체가 있는 가림 r = 0.71(재현). 그래서 r 하위 q%를 보류하면 **위반부터 빠집니다**(I-09).
- "해당 없음"과 "결측"의 구분: 없습니다(손·가림체 없음 = 결측).
- Track stability와 판별 정확도의 관계: 검증되지 않았습니다. 64가 `rel_auroc_correct`를 내므로 실제 값으로 확인할 수 있습니다.
- Instance ambiguity: `n_same_noun_alive = 0`이 한 항목입니다.
- 사건 전후 관측 가능 범위(창 잘림): 반영하지 않습니다.
- correctness probability처럼 표현하는가: 코드와 문서는 "학습 없음·검증 안 된 값"이라고 적습니다 ✓. 이름(reliability)이 확률처럼 읽히므로 논문에서는 "evidence coverage score" 같은 이름을 권장합니다.

세 상태의 구분:

| 상태 | 현재 코드에서 |
|---|---|
| 1. 사람이 판단할 수 없음 | 66의 `unobservable`(사람 시트에만) |
| 2. perception evidence 부족 | 결측 비트(위 문제 때문에 순수하지 않음) |
| 3. 모델이 보류 | `selective_metrics`가 r 하위 q%를 보류 |

세 상태가 코드에서 따로 집계되지 않고, 2와 3이 같은 r로 묶여 있습니다.

Coverage / Selective risk / Abstention rate의 분모(`selective_metrics`):
- coverage = 보류하지 않은 **전체 후보**(unknown, normal(P) 포함)의 비율. 보류 분위수를 **평가 집합 자체**에서 정합니다 → risk–coverage 분석으로는 괜찮지만 배포용 고정 임계값이 아닙니다. 배포용 r 임계값을 dev에서 동결하는 경로는 없습니다.
- viol_recall·fp_rate·risk = 보류되지 **않은** 라벨 행(violation + CN-normal) 안에서만 계산합니다. **보류된 위반이 recall 분모에서 사라집니다**(재현: 실제 25% → 보고 100%)(I-10).
- 보류 0% 결과(`abstain_0_*`)는 기본으로 출력됩니다 ✓.

---

## 10. 평가와 통계

| 지표 | 결과 |
|---|---|
| AUROC/AP(violation vs CN-normal) | sklearn, 클래스가 하나면 NaN ✓ |
| AUROC vs normal(P) | `subset != CN` → **HN normal 포함**. 이름 오해 소지(P2) |
| 원인별 FP 율(정상 가림·이동·추적 실패 등) | **후보 단위 비율**이고 `fp_rate_*`로 이름 붙음 ✓. FP/video와 섞이지 않음 ✓. 원인은 휴리스틱 |
| Violation recall at τ | 후보 단위 ✓ |
| Unknown 수 / CN-normal과 normal(P) 구분 | ✓ |
| Object coverage / candidate recall | **후보가 0개인 GT 영상의 사건을 분모에서 뺌**(재현: 0.5 → 1.0으로 보고)(I-12) → G-C 과대 |
| Joint AP | 사건당 첫 violation 후보만 TP, 나머지 violation·unknown 후보는 FP. 분모 n_gt도 후보가 있는 영상만(I-12) |
| One-to-one matching | 라벨 단계에서 없음(I-04). joint AP에서는 `gt_idx`로 사건당 1개 |
| Temporal hit | 영상 최고점 후보의 t_c 또는 t_v가 ±0.5 s 안. 분모 = GT와 후보가 둘 다 있는 영상 |
| NMS | 없음(v3.1이 핵심에서 뺌) ✓ |
| FP/video | 분자 = τ를 넘은 CN/HN 후보 수, 분모 = **후보가 1개 이상인** CN/HN 영상 수(재현: 0.1 → 0.5)(I-11). `tau_fp_per_video`도 같은 분모 |
| Recall at calibrated τ | τ = fold-train CN in-sample(I-08). 합성 재현에서 목표 0.1 FP/video가 held-out에서 0.41 |
| Scene bootstrap | scene을 복원추출 ✓(영상·후보 단위 아님) |
| **Paired bootstrap(모델 차이)** | **없음.** 모델별 CI만 냅니다(I-15) |
| 65 Go/No-Go | G-A가 docstring에는 "CI 하한"이라고 되어 있지만 **fold 평균**으로 판정합니다. G-C·G-D·G-E는 `shrink_gauss` 기준(v3.1에서는 비교군). G-F는 생성기별 AUROC 범위를 빠뜨림. 종합 판정은 출력하지 않습니다 ✓(I-16) |
| Go/No-Go 해석 | 65 문구는 "통과 ≠ 성공"이라고 적습니다 ✓. 다만 G-C(자동 후보 재현율)와 G-B(밀도)를 맥락 검증과 같은 목록에 두고 있어서, 표를 그대로 읽으면 핵심 연구까지 No-Go로 오독할 수 있습니다 → 65에서 "핵심(G-A, G-D, G-E, G-F) / 비교군·확장(G-B, G-C)"으로 나눠 출력할 것을 권장합니다 |

---

## 11. Baseline과 Ablation

| 비교 | 공정성 |
|---|---|
| Rule vs learned | 같은 후보, 같은 τ 규칙 ✓. rule은 v1b의 **근사**라고 표기해야 함(I-26) |
| Visibility-only vs Full | 같은 학습 방식의 행 없음(I-21) |
| VideoMAE-only vs +Context | I-02로 현재 비교 불가 |
| Logistic vs MLP | 같은 특징, 같은 fold ✓. 정칙화·조기종료 방식이 다름(명시 필요) |
| Supervised vs CN density | 학습 데이터가 다름(밀도 모델도 normal(P) 혼입, I-07) + 점수 포화(I-14) |
| 군 제거 / 단독 | **재학습** 방식 ✓(입력만 바꾸는 방식 아님). 군 안의 결측 비트도 함께 빠짐 ✓ |
| 출처 제거(sam/moge/recheck/link/raft) | 재학습 ✓. 남는 간접 정보: moge를 빼도 `occluder_missing`이 남는데 이는 depth_missing과 거의 같은 정보(가림체 없음)입니다. link를 빼도 **link가 트랙 자체를 합친 효과는 후보 생성에 남습니다**. raft 제거는 I-01을 고치기 전에는 해석할 수 없습니다 |
| Missingness-only / Type+length-only | 지도 logistic ✓ |
| Context shuffle | 학습한 모델에 **입력만** 셔플(정상). kind×생성기 층 안에서 군의 열을 함께 행 순열 ✓. 비현실적 조합 문제: A 후보는 pre 특징이 0이고 R은 returns_post가 0인데, kind로 층을 나누므로 이 구조는 지켜집니다. 다만 군 사이의 물리적 일관성(예: ov_at과 occ3d_front)은 깨집니다 → 성능 하락을 "그 군이 정보를 가짐"의 하한 근거로만 해석해야 합니다 |
| 하드 게이트 추가 | `plus_hard_gate`만 있습니다. docstring의 "hard gate alone"은 없지만 rule_v1b 행이 그 역할을 합니다 |

---

## 12. 시각화와 Explainability (67)

| 항목 | 판정 |
|---|---|
| SAM overlay | 대상 빨강, 손 파랑, 기타 회색, 마지막 위치 노랑 ✓. 1/4 마스크를 원본 크기로 nearest 확대 ✓ |
| MoGe depth | 마지막으로 보인 프레임에 가장 가까운 기하 프레임의 z, valid 밖은 NaN ✓. "relative, not metric"이라고 적지만 MoGe-3은 metric point map을 냅니다. 프레임 간 비교는 근사라고 쓰는 편이 정확합니다 |
| RAFT flow map | 사건 시점 t를 포함하는 스텝을 보여줍니다. **특징이 실제로 쓴 스텝(g_unocc)과 다를 수 있습니다** |
| DINO similarity | N/A로 표시 ✓ |
| Context heatmap | `nan_to_num` 후 checkpoint의 평균·표준편차로 표준화 ✓. 라벨의 "CN-train stats"는 틀림(fold-train 라벨 행 전체) |
| Logistic contribution | coef × z. **합 + intercept = 실제 logit**(검수 테스트 통과). intercept는 제목의 logit 값에만 반영되고 막대에는 없습니다. 결측 비트 기여는 막대에 포함 ✓. 부호: 빨강 = 위반 쪽 ✓ |
| MLP attribution | docstring은 integrated gradients라고 하지만 **미구현**(MLP checkpoint면 "no logistic checkpoint" 표시)(I-18) |
| Evidence record | ✓(판정 아님). `nearer_surface`가 depth 결측일 때 False로 표시(None이어야 함, P2) |
| Violation score timeline | 없음 |
| 사례 선정 | OOF 점수 규칙(위반 상위·하위, CN 오탐 상위) ✓(손으로 고르지 않음). 그러나 **모든 사례를 fold_0 checkpoint로 설명합니다**. 사례의 약 4/5는 fold_0 모델이 학습한 행이고, 카드의 logit ≠ 선정에 쓴 OOF 점수입니다(I-18) |
| 좌표·timestamp | 프레임 t = round(t·fps) ✓. 패널 시각 −1, −0.5, 0, +0.5, +1 s ✓ |
| 원본 영역과 attribution 연결 | 특징 단위 막대만 있고 영상 영역과 연결하지 않음(설계상) |
| Attention vs gradient | attention 사용 없음 ✓ |
| 과대해석 방지 | docstring이 지각 증거와 판단 증거를 분리합니다 ✓. 카드는 설명 자료이지 성능 근거가 아닙니다 |

---

## 13. 기존 테스트와 추가 synthetic test

### 13.1 187개 중 핵심 경로 테스트

pilot 경로는 5개입니다: `test_context.py` 2개(후보 종류, 대표 특징 값, match_gt, step_table), `test_pilot.py` 3개(모델 fit/score/save/load를 **같은 프로세스에서** 확인, in-sample 지표, 셔플, bootstrap, logistic 로그). scripts 61–67을 실행하는 테스트는 없습니다. 합성 raw의 S_idx 간격이 균일하고, recheck 키가 area>0 기준과 같으며, link_score가 모두 1이라서 I-01·I-03·I-05가 드러나지 않았습니다.

### 13.2 요청 상황별 커버리지

| 상황 | 기존 | 검수 테스트(`test_audit_pilot.py`) |
|---|---|---|
| 갑작스러운 소멸 | ✓ | ✓ |
| 갑작스러운 등장 | ✓ | — |
| 정상 가림 및 복귀 | ✗ | 신뢰도 비교에 사용 |
| 가림 이후 미복귀(R) | ✓ | ✓ |
| 화면 밖 이동 | ✗ | ✗ |
| 정지 가림체 뒤로 이동 | ✗ | ✗(코드 검토만) |
| 손·물체 동반 이동 | ✗ | 카메라 pan 반례 |
| 카메라 움직임 | ✗ | ✓ |
| 동일 명사 객체 두 개 | 부분 | ✓(중복 트랙) |
| ID switch / 재연결 | ✗ | ✓(link_tracks 실제 호출) |
| Tracker miss | ✓ | ✓(recheck 키) |
| Missing depth | ✗ | ✓(가림체 없음 = depth 결측) |
| Recheck 미실행 | ✗ | ✓ |
| 영상 시작·종료 | ✗ | ✓(종료) |
| 중복 GT 매칭 | ✗ | ✓ |
| 정상 AUROC/AP | in-sample | — |
| FP/video | 부등식만 | ✓(분모) |
| Scene leakage 방지 | ✗ | ✓(fold 분리·생성기 묶음) |
| Checkpoint reload | 같은 프로세스 | ✓(새 프로세스, 8종) |
| Test 접근 차단 | ✗ | ✗ |
| Feature ablation 실제 적용 | ✗ | ✗(코드 검토: 재학습 확인) |
| Logistic contribution = logit | ✗ | ✓ |

### 13.3 검수 테스트 결과 (28개 = 15 실패 + 13 통과; 실패 = 문제 재현)

| 테스트 | 결과 | 관련 이슈 |
|---|---|---|
| test_issue_flow_units_depend_on_geometry_spacing | 실패: 같은 운동인데 0.20 vs 0.10 | I-01 |
| test_issue_cam_flow_not_time_normalised | 실패: 0.0125 vs 0.05 | I-01 |
| test_issue_recheck_key_mismatch_with_min_area | 실패: recheck가 있는데 missing = 1 | I-03 |
| test_issue_relinked_near_marks_whole_merged_segment | 실패: 재연결 3.25 s 뒤 후보도 1 | I-05 |
| test_issue_comotion_from_camera_pan | 실패: 0.63 | I-20 |
| test_issue_duplicate_same_noun_track_is_occluder | 실패: ov_at = 1 | I-06 |
| test_issue_reliability_penalises_unexplained_disappearance | 실패: r 0.43 < 0.71 | I-09 |
| test_issue_one_gt_event_labels_several_candidates | 실패: 1개 사건에 violation 3개 | I-04 |
| test_issue_supervised_and_density_train_on_normal_P | 실패 | I-07 |
| test_issue_selective_recall_drops_abstained_violations | 실패: 1.0(정답 0.25) | I-10 |
| test_issue_fp_per_video_denominator_excludes_cn_without_candidates | 실패: 0.5(정답 0.1) | I-11 |
| test_issue_candidate_recall_ignores_gt_videos_without_candidates | 실패: 1.0(정답 0.5) | I-12 |
| test_issue_density_calibrated_score_saturates | 실패: 50개 중 고유값 1개 | I-14 |
| test_issue_tau_from_in_sample_train_scores | 실패: 0.41 FP/video(목표 0.1) | I-08 |
| test_issue_45_rejects_split_dev | 실패: argparse invalid choice | I-02 |
| test_ok_logistic_gradient_matches_objective | 통과(상대오차 < 1e-5) | — |
| test_note_logistic_gradient_off_when_saturated | 통과(불일치 기록) | I-22 |
| test_ok_logistic_contribution_sums_to_logit | 통과 | — |
| test_ok_checkpoint_matches_trained_model_in_fresh_process × 8 | 통과 | I-13 참고 |
| test_ok_scene_folds_disjoint_and_generator_grouped | 통과 | — |
| test_note_end_of_video_censoring_only_via_gap_len | 통과(gap_len만 다름) | P2 |

실행: `MATTER_REPO=~/ghj/matter python -m pytest -q -p no:cacheprovider test_audit_pilot.py` (CPU, 약 12 s). 수정하면 `test_issue_*`가 통과로 바뀌도록 올바른 동작을 assert합니다.

---

## 14. Real-data Smoke Test

**서버와 raw cache에 접근할 수 없어서 실행하지 않았습니다.** 아래 항목은 모두 미확인입니다.

### 14.1 실행 전 주의
- 62·64·65는 `work/pilot/` 안의 파일을 **덮어씁니다**(출력 이름 옵션 없음). 이전 pilot 결과가 있으면 먼저 복사해 두세요: `cp -r <work>/pilot <work>/pilot_bak_1212`.
- `62 --limit 60`은 현재 **생성기 1개만** 뽑습니다(I-19; dev 분할표로 모의 실행하니 Hailuo 2.3 × 60). I-19를 고친 뒤 돌리거나, 결과에 이 한계를 적어야 합니다.
- 전체 파일럿(64 전체 fold)은 P0를 고치기 전에 실행하지 않습니다.

### 14.2 명령
```bash
cd ~/ghj/matter && git pull && conda activate matter    # S= 설정 (RUN_GPU.md 75행)
python -m pytest -q tests/test_context.py tests/test_pilot.py
MATTER_REPO=. python -m pytest -q -p no:cacheprovider <경로>/test_audit_pilot.py      # 15 fail 이 기대값(수정 전)
python scripts/61_pilot_audit.py $S --raw raw --split dev --limit 60
/usr/bin/time -v python scripts/62_pilot_context.py $S --raw raw --split dev --limit 60    # 시간·peak RSS
python <경로>/audit_smoke_checks.py --repo . --cand <work>/pilot/candidates_dev.pkl \
       --raw <work>/raw --videos <work>/videos.pkl --out <work>/pilot/audit_smoke.md
# (P0 수정 후) 64는 --fast --folds 2 로 경로만 확인
python scripts/64_pilot_models.py $S --split dev --folds 2 --boot 20 --fast
```

### 14.3 기록할 항목과 출처

| 항목 | 출처 |
|---|---|
| 처리 영상 수, raw 누락 | 62 stdout, `timing_dev.json` |
| 후보 수, D/A/R 분포 | 62 stdout |
| positive/negative/unknown | 62 stdout, audit_smoke B |
| 특징별 결측률(비트 기준), 상수 특징, NaN/Inf, 최종 차원 | audit_smoke A (64의 features.csv `missing_rate`는 NaN 비율이라 항상 0, I-23) |
| fold별 표본 수 | 64 models.csv `n_train`/`n_val` |
| Train/Val loss, checkpoint, roundtrip | training_logs, roundtrip.json(+ 검수 테스트의 새 프로세스 비교) |
| 실행 시간·메모리 | timing JSON, `/usr/bin/time -v` |
| recheck 키 불일치율 | audit_smoke C |
| flow 단위 배율 분포 | audit_smoke D |
| relinked_near 의미 | audit_smoke E |
| r과 라벨의 상관 | audit_smoke F |
| CN 분모 | audit_smoke G |
| 대표 사건(정상 가림 / 실제 소멸 / 추적 오류)의 측정값과 원본 비교 | `67 --top 12 --model supervised`로 카드를 만든 뒤 사람이 확인(I-18을 고치기 전에는 모델 기여 패널을 해석하지 않음) |

Smoke 수치는 구현과 데이터의 정합성 확인용이며, 성능 근거로 쓰지 않습니다.

---

## 15. 이슈 목록

공통 열: 상태 / 근거 / 재현 / 과학적 영향 / 영향받는 실험 / 최소 수정 / 수정 검증 / 재실행

### P0

**I-01 RAFT 특징의 시간 단위 오류** (`matter/context.py` 212–226, `candidates_and_context.flow_at`)
- 상태: **확인됨**. `flow_mag_pre`를 실제 스텝 S_idx[i+1] − S_idx[i]가 아니라 S_idx[1] − S_idx[0]로 나눕니다. `cam_flow`, `flow_out_pre`, `rel_flow_occ`는 기하 스텝당 값입니다. S_idx는 4 fps 기본 프레임에 사건 주변 dense 프레임(영상당 **최대 40**; 24 fps라면 사건 하나의 ±1 s 창만으로도 거의 다 참)을 섞으므로, 스텝이 사건마다 1~7프레임으로 달라집니다.
- 재현: `test_issue_flow_units_*`(2배), `test_issue_cam_flow_*`(4배).
- 영향: RAFT 특징 4개의 값이 물리 속도가 아니라 "그 사건이 dense 구간에 들었는가"를 함께 실어 나릅니다. dense 배정은 영상 안 사건 순서와 수로 정해지므로 영상 단위 지름길이 될 수 있습니다(크기 미확인).
- 영향받는 실험: M3 supervised·MLP·밀도(40특징), 출처 제거 `raft`, 셔플·군 절제(spatial/temporal), 67 카드.
- 최소 수정: `flow_at`이 `dt = S_idx[i+1] − S_idx[i]`를 함께 돌려주고, 네 특징을 모두 `/ max(G[1],1) * fps / dt`(정규화 폭/초)로 계산.
- 검증: 위 두 테스트 통과, audit_smoke D에서 배율이 1인지 확인.
- 재실행: 62부터.

**I-02 M2/M4(VideoMAE window): 실행 불가 + in-sample 누수** (`scripts/45_m0_sliding.py` 44, 72; `scripts/09_train_videomae.py` 25–35; `64` 208–221)
- 상태: **확인됨**(코드). `--split` choices가 `["val","test"]`라서 계획의 `--split dev --all`이 거부됩니다. `--split val`로 돌리면 `m0_sw_val.csv`가 생기는데 64는 `m0_sw_dev.csv`를 찾습니다. 더 큰 문제로, 45가 쓰는 e3 checkpoint는 **train 전체로 학습하고 val로 early stopping**한 모델이라 dev 후보 전부가 in-sample입니다. 학습 라벨(P vs 나머지)이 violation과 강하게 상관합니다.
- 재현: `test_issue_45_rejects_split_dev`.
- 영향: argparse만 고치면 M2/M4가 **누수된 상태로 높게** 나옵니다. "Context가 VideoMAE보다/에 더해 낫다"는 비교가 무효가 됩니다.
- 영향받는 실험: M2, M4, Tab 3.
- 최소 수정: 파일럿에서는 M2/M4를 N/A로 유지(현재 동작)하고, 65에 "VideoMAE checkpoint가 dev를 학습함 → 파일럿에서 비교 불가"를 명시. 비교가 꼭 필요하면 64의 scene fold와 같은 fold로 VideoMAE를 재학습(GPU)하고 fold별 window logit을 붙입니다.
- 검증: 45를 `--split dev`로 실행할 때, 학습 fold 정보가 없으면 거부하는 assert.
- 재실행: M2/M4를 계산했다면 전부 폐기.

### P1

| ID | 위치 | 상태 | 내용·근거 | 영향 | 최소 수정 | 검증 | 재실행 |
|---|---|---|---|---|---|---|---|
| I-03 | context.py 239–242 ↔ pipeline.py 150–162 | 확인됨(합성), 실제 빈도 미확인 | recheck 키는 area>0 run(0.0005) 기준, context는 area≥0.001 기준 → 사라지기 직전 면적이 0.0005–0.001이면 키 불일치 → `reseg_missing = 1`. 예산 8회/영상, TOOL 제외 | reseg 특징, `cause_label` tracker_miss, r, rule_v1b, 출처 제거 recheck | 키 조회를 ±k 프레임 안 같은 obj_id·kind로 바꾸거나, run 계산을 `area > 0`으로 통일(가시성은 그대로 두고 키만) | test_issue_recheck…, audit_smoke C | 62~ |
| I-04 | context.py 343–363, 62 61–66 | 확인됨 | 한 전문가 사건에 D+R, 같은 명사 여러 트랙, 명사 없는 문장이면 다른 물체까지 violation(재현 3개). `statement_nouns`가 문장의 모든 어휘 명사를 포함. 사건 일대일 배정 없음 | 양성 수 부풀림, scene 내 상관된 양성, AUROC/AP 과대 가능 | (a) 명사 없는 GT는 unknown 처리, (b) 사건당 대표 후보 1개만 violation(나머지는 unknown), (c) 명사는 LLM 물체 head 우선 | test_issue_one_gt…, audit_smoke B | 62~ |
| I-05 | context.py 286–287, linking.py 32–40 | 확인됨 | link_score가 합쳐진 뒤 트랙 **전체**에 기록되고, IoU = 1이면 1.0. `merged_from` 미사용 | "재연결 사건" 특징이 "합쳐진 구간 소속"으로 바뀜. 출처 제거 `link` 해석 왜곡 | 재연결 시점 = 합쳐진 구간의 첫 프레임 집합(present_runs(link_score<1) 또는 merged_from + 원래 끝점)으로 정의해 ±2 프레임 판정 | test_issue_relinked…, audit_smoke E | 62~ |
| I-06 | context.py 151–176 | 확인됨 | 같은 명사의 중복 트랙, 용기, 표면 마스크가 가림체가 됨(재현 ov_at = 1) | 정상 가림으로 잘못 설명, cause 층 오분류 | 가림체 후보에서 같은 명사이면서 IoU가 높은 트랙 제외, 중복은 정체성 특징으로 이동 | test_issue_duplicate… | 62~ |
| I-07 | pilot.py 139, 154–164; 64 `fit_score` | 확인됨 | 밀도·이력 모델이 normal(P)·HN normal로 학습(계획: CN만). supervised도 normal(P) 포함이고 끌 스위치가 없음. v2_cvp는 모든 스텝 | 밀도 모델이 실제 위반을 정상으로 학습. 사용자가 요청한 "normal(P) 포함/제외" 비교 불가 | `normal_set ∈ {cn, cn+p}` 인자 추가, 밀도·v2는 CN 고정, 64가 두 설정 모두 출력 | test_issue_supervised_and_density… | 64 |
| I-08 | 64 239–245 | 확인됨(방향), 크기 미확인 | τ = fold-train CN in-sample 점수 | held-out FP/video가 목표보다 큼(합성 0.41 vs 0.1) → recall@τ, 원인별 FP, selective, G-D 모두 영향 | fold-train 안에서 inner scene-CV OOF 점수로 τ 결정 | test_issue_tau… | 64 |
| I-09 | pilot.py 489–495 | 확인됨(합성) | r이 가림체 없음·손 없음을 신뢰도 낮음으로 셈 → 위반과 역상관 | abstention 표가 "위반을 버리는 기능"이 됨 | occluder/depth를 "가림체가 있을 때만" 적용(해당 없음은 1), hand_missing 제거, 각 항목 의미 문서화 | test_issue_reliability…, audit_smoke F | 64 |
| I-10 | pilot.py 498–516 | 확인됨 | 선택적 recall·FP·risk가 보류되지 않은 행 안에서만 계산됨. 분위수는 평가 집합에서 | 보류된 위반이 사라짐(재현 0.25 → 1.0) | `viol_recall_all` = 탐지되고 보류되지 않은 위반 / 전체 위반을 추가. dev에서 동결한 r 임계값 버전 추가 | test_issue_selective… | 64 |
| I-11 | pilot.py 248–253, 324–327 | 확인됨 | FP/video 분모 = 후보 있는 영상만 | FP/video 과대, τ 보정 기준이 0.1 FP/video와 다름 | 분모에 dev CN/HN 영상 전체 수를 전달 | test_issue_fp_per_video… | 64 |
| I-12 | pilot.py 281–319 | 확인됨 | candidate_recall·object_coverage·joint AP의 n_gt가 후보 있는 GT 영상만 | G-C 과대, 깔때기 왜곡 | gts 전체를 기준으로 n_gt 계산 | test_issue_candidate_recall… | 64·65 |
| I-13 | 64 326–343 | 확인됨(코드) | roundtrip이 load ↔ load 비교. v2_cvp·M2/M4 제외 | 재현성 주장의 근거 무효. 실제 저장 충실도는 검수에서 8종 통과 | 부모 프로세스에서 `fit_score`가 반환한 메모리 모델 점수를 저장해 두고 비교 | 검수 테스트(8종) | 64 |
| I-14 | pilot.py 177–182 | 확인됨 | 밀도 calibrated 점수 = train-normal ECDF → 최댓값을 넘으면 1.0으로 동점 | 밀도 vs supervised(G-B) 비교가 밀도 쪽에 불리 | 점수 = raw NLL에서 유형별 train-normal 중앙값·MAD를 빼고 나눈 값(순위 보존) 또는 ECDF 위쪽 꼬리 외삽 | test_issue_density… | 64 |
| I-15 | 64 311–324, 65 | 확인됨 | paired scene bootstrap 없음, G-A가 CI가 아니라 평균 | 모델 차이 유의성 판단 불가 | 같은 scene 표본으로 두 모델 지표 차이의 CI를 계산하는 함수 하나 | 단위 테스트(같은 점수 → 차이 0) | 64·65 |
| I-16 | 65 101–110 | 확인됨 | G-C/D/E가 shrink_gauss 기준, G-F 생성기 범위 없음, 핵심/확장 구분 없음 | v3.1의 주 모델 판정이 빠짐, No-Go 오독 가능 | supervised(+mlp) 기준으로 바꾸고 섹션 분리 | — | 65 |
| I-17 | 63 194–201, 66 | 확인됨 | 시트에 stratum, subset, generator, 휴리스틱 원인 노출. 이중 주석 배정·κ 없음. 66이 "True-oracle"라고 표기 | 사람 평가의 독립성 훼손 | 주석용 시트(블라인드 열만)와 키 파일 분리, 20%를 두 사람에게 배정, Cohen's κ, 이름은 "human-verified candidate evaluation" | — | 63 |
| I-18 | 67 140–151, 96–108 | 확인됨 | --top 사례를 모두 fold_0 모델로 설명, MLP IG 미구현 | 카드의 기여가 OOF 판정과 다른 모델의 것 | 사례별 OOF fold의 checkpoint를 쓰도록 `oof_scores.pkl`에 fold 번호 저장, docstring 정정 | — | 67 |
| I-19 | 62 37–39 | 확인됨(dev 분할표 모의) | --limit 표본이 생성기 1개 | smoke가 생성기 다양성 검증 불가 | subset×model 별로 scene을 돌아가며 뽑기 | 모의 실행에서 생성기 수 ≥ 4 | 62 smoke |
| I-20 | context.py 160–166, 250–264, 228–231 | 확인됨/의심 | comotion 카메라 pan 0.63, A 후보의 "pre" 특징은 등장 뒤 정보 또는 0, 해당 없음 = 0(비트 없음), speed가 gap을 건넌 차분 포함 | 관계 특징의 물리 의미 약화, cause "carried" 오분류 | 손·물체 속도에서 cam_flow(또는 배경 flow) 빼기, A용 특징 이름 분리 또는 문서화, "해당 없음" 비트 | test_issue_comotion… | 62~ |
| I-21 | 64 MODELS | 확인됨 | 같은 학습 방식의 visibility-only 대조 없음 | "맥락이 이득"과 "지도학습이 이득"이 섞임 | `supervised_history`(supervised + HISTORY 4특징) 행 추가 | — | 64 |

### P2

| ID | 위치 | 내용 | 최소 수정 |
|---|---|---|---|
| I-22 | pilot.py 55–64 | `log(p + 1e-9)`와 정확한 gradient의 불일치(포화 시 0.5%), `exp` overflow | `np.logaddexp`로 목적함수 작성 |
| I-23 | 64 300 | features.csv `missing_rate` = NaN 비율(항상 0) | 결측 비트 평균으로 대체 |
| I-24 | pilot.py `save`, 64 | checkpoint에 git commit, fold scene 해시, 라벨 규칙 버전, τ 없음. GMM 수렴·shrinkage 미기록. MLP `converged` 이름 | 메타데이터 dict 추가 |
| I-25 | data/physion_eval_splits.csv | 저장소에 test subset 라벨 포함(공개 데이터지만 실수로 보기 쉬움). 이번 검수에서 test CN 2행이 출력됨 | split·scene만 남긴 파일과 라벨 파일 분리 |
| I-26 | pilot.py 30–39 | `rule_v1b`가 v1b 엔진이 아닌 근사 | 이름·문서에 "v1b-like" 명시 |
| I-27 | pilot.py 126–132 | 주석 "CN-train stats", "NaN → 0 after standardization"이 코드와 다름 | 주석 정정 |
| I-28 | 61 40–41, 65 132 | 61 --limit은 앞에서부터 선택, 65가 66 결과를 읽지 않음 | 정정 |
| I-29 | context.py 233–238 | 끝 부근 censoring을 `gap_len`으로만 표현, `same_noun_start_dist` 기본 1.0 | censored 비트 추가 |

### Research concerns

| ID | 내용 | 검증 방법 |
|---|---|---|
| R-1 | violation(P 영상) vs CN-normal(CN 영상)은 영상 단위 차이(트랙 수, 손 유무, 예산 소진에 따른 reseg_missing, 생성기)를 함께 잽니다 | **violation vs normal(P) within P 영상**, 같은 scene 쌍을 공동 주 결과로. 영상 단위 특징만 쓰는 통제 모델. 생성기별 AUROC |
| R-2 | 전문가 라벨: LLM 추출(0.719), 캡션 밖 물체 63%는 후보 불가, V3–V6는 normal(P)로 섞임 | 61 funnel, 사람 시트(I-17 수정 후) |
| R-3 | 휴리스틱 원인 라벨과 특징이 순환적 | 원인별 지표는 사람 원인 기준으로만 주장 |
| R-4 | MoGe 깊이를 다른 프레임끼리 비교(d_obj@g_unocc vs d_occ@t) | 같은 프레임 배경 깊이로 정규화한 비율 대 원래 값 비교 |
| R-5 | 생성 영상의 CN을 "모든 변화가 설명됨"으로 가정 | 사람 시트의 CN 행 비율 |
| R-6 | 2D 기반 관계·정체성 특징(손 포함·용기·같은 명사)의 물리 타당성 | 67 카드와 사람 원인의 일치 |

---

## 16. 요약 답변

1. **계획서와 코드의 일치**: 구조(후보 → 40열 C → 학습 헤드 → OOF 평가 → 저장 → 보고)는 계획과 일치합니다. 어긋나는 곳은 밀도·v2 모델의 학습 데이터(CN만 아님), 65의 판정 기준 모델, 45 실행 인자, smoke 표본, 사람 시트 블라인드, RAFT 포함 여부의 문서 간 충돌, "35 특징" 표기입니다.
2. **35개 특징의 타당성**: 모든 특징의 식은 이름이 가리키는 방향으로 구현되어 있습니다(깊이 부호 포함). 그러나 RAFT 4종은 단위 오류(P0)가 있습니다. `depth_missing`·`occluder_missing`은 결측이 아니라 "가림체 없음"입니다. `relinked_near`·`reseg_*`·`comotion`·`container_*`는 이름보다 약하거나 다른 양을 잽니다. 2D 기반 특징이 대부분입니다.
3. **라벨·평가의 신뢰성**: 모든 라벨은 weak label이고, 핵심 평가는 candidate-conditioned입니다. 중복 양성, normal(P) 혼입, 분모 오류(FP/video, candidate recall), in-sample τ, paired 검정 부재가 있습니다. 모두 몇 줄 수정으로 고칠 수 있습니다.
4. **학습 로그와 Head 저장**: 로그와 checkpoint는 실제 실행 경로에서 저장됩니다. 학습한 모델과 새 프로세스에서 load한 checkpoint의 점수는 8종 모두 일치합니다(검수가 직접 확인). 다만 64의 roundtrip 자체는 이를 검증하지 않고, logistic의 val loss는 최종 1회뿐이며, 메타데이터(커밋, fold 해시, τ)가 없습니다.
5. **실제 데이터 검증**: **실행하지 못했습니다(서버 접근 불가).** 명령과 읽기 전용 점검 스크립트를 §14에 남겼습니다.
6. **Critical issue**: I-01(RAFT 단위), I-02(M2/M4 누수). 파일럿 해석 전에 함께 고쳐야 하는 P1: I-03, I-04, I-07, I-08, I-10, I-11, I-12, I-13, I-19.
7. **파일럿 실행 가능 여부**: 위 항목을 고친 뒤 smoke(§14)로 C·D·F 점검을 통과하면 실행할 수 있습니다.

## 17. 최종 판정: **CONDITIONAL GO**

- 근거: 연구 질문을 검증하는 실험 골격(같은 후보·같은 scene fold·OOF·재학습 절제·통제 모델·저장)은 갖춰져 있고, 저장 충실도와 logistic 수학은 맞습니다. 반대로 지금 상태로 돌리면 RAFT 특징과 M2/M4 결과를 믿을 수 없고, FP/video·recall·selective 표가 체계적으로 한쪽으로 치우칩니다.
- 조건(전체 파일럿 전):
  1. I-01 수정
  2. M2/M4는 N/A 유지와 사유 명시(I-02)
  3. I-03, I-04, I-07(normal 집합 스위치), I-08, I-10, I-11, I-12, I-13, I-19 수정
  4. `test_audit_pilot.py`의 해당 `test_issue_*` 통과
  5. smoke 60개(생성기 혼합) + `audit_smoke_checks.py`로 recheck 불일치율, flow 배율, r–라벨 상관 확인
- 해당 표를 보고하기 전에 고칠 것: I-09, I-14, I-15, I-16, I-17, I-18, I-21.
- 187개 테스트 통과와 합성 데이터 실행은 이 판정의 근거로 쓰지 않았습니다.
