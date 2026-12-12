# MATTER — Autonomous Execution Hand-off (for Claude Code)

- 작성: 2026-12-12 (채팅 세션 → Claude Code 인수인계). 기준 커밋: 이 문서와 함께 푸시되는 커밋 ("pilot: audit fixes I-01..I-23, tau inner-OOF, paired bootstrap, 60_hand_probe, handoff").
- 읽는 순서: 이 문서 전체 → `docs/CODE_FIX_LOG.md` → `docs/MATTER_CODE_AUDIT_REPORT.md` → `docs/MATTER_PILOT_EXECUTION_PLAN.md` → 코드.
- 언어: 사용자와의 기록(진행 파일)은 한국어. 코드 주석·docstring은 영어.
- 마감: 발표 12/16(수), 보고서·코드 12/20. 논문은 CVPR LaTeX 4–8쪽, Team Contribution + AI Usage Statement 포함, 과제 요건 (a) "unseen data 실행 설명 + 예시 명령 + held-out test 파일".

---

## 1. Research Context

### 1.1 목적과 최종 연구 질문
생성 영상(Physion-Eval)에서 **물체 영속성 위반**(물체가 이유 없이 사라짐 V1 / 나타남 V2)을 찾는다. 최종 연구 질문은 하나:

> **Can explicit physical context improve the verification of object-permanence violations in generated videos?**

즉 "어떤 물체가 어느 시점에 사라졌다/나타났다"가 **주어졌을 때**, 그 사건 주변의 명시적 물리 맥락(가림·화면 이탈·손 상호작용·용기·동일 명사 재등장·깊이·흐름)을 벡터로 만들어 학습된 판정기가 **정상(설명 가능) vs 위반(설명 불가)**을 더 잘 가르는가.

### 1.2 기존 방향 → 현재 방향, 바꾼 이유
| 단계 | 방향 | 왜 바꿨나 |
|---|---|---|
| v1b 규칙 엔진 (12/9 이전) | SAM 트랙의 가시성 변화에 손으로 쓴 규칙(가림/이탈/도구 제외 등) 수십 개 | 규칙이 늘수록 설명 불가. 영상 단위 AUROC ~0.65, 시점 적중 4.8%(우연 7.4%). 장면 내 분리 0.52 → 영상 단위 신호는 캡션·생성기 지름길 |
| v2 조건부 가시성 NLL | p(v_{t+1}\|이력)로 놀람 점수 | 가시성 이력만으로는 가림과 소멸이 같은 패턴 |
| v3 Context-aware verification (12/12) | 후보 → 4군 맥락 벡터 C=[spatial; temporal; relational; identity] → 학습 판정기 | 사람 시각의 규칙 대신 **측정 가능한 물리 맥락을 전부 벡터로** 넣고 판정은 학습에 맡김 |
| **v3.1 (현재)** | RQ 하나로 축소. **핵심 = 후보/오라클 조건부 검증**, **확장 = 자동 탐지**. 연속 위반 점수 + 비학습 증거 신뢰도 r + 보류(선택적 예측) + 증거 기록 | 후보 생성(추적) 실패와 맥락 벡터 판별력을 **분리**해서 평가해야 RQ에 답할 수 있음. 60편 파일럿에서 후보 재현율 ~20%가 확인되어 이 분리가 더 중요해짐 |

### 1.3 핵심 연구 vs 확장 연구
- **핵심 (Core)**: 사건(객체+시점)이 주어졌을 때의 검증. 두 가지 평가 이름을 구분해서 쓴다.
  - *Candidate-conditioned verification*: 자동 D/A/R 후보 중 전문가 사건과 매칭된 것 (62→64). 후보 생성 품질에 의존.
  - *GT-time-conditioned verification* (= 새로 만들 `context_at` + 70): 전문가 명사+시점으로 트랙을 지정해 맥락을 추출. **가시성 전이가 없어도 평가**. 현재 캐시만으로 가능. 기존 judged 트랙이 있어야 하므로 탐지·추적에 일부 의존함을 명시.
  - *True-oracle verification*: 사람이 객체 위치/인스턴스까지 지정. 소규모(사람 시트), 조건부.
- **확장 (Extension)**: 자동 탐지(사건 단위 joint AP, R@τ, 시점 적중, FP/video). 후보 생성 확장(면적/형태/DINO/RAFT/MoGe 변화 점수)은 전체 dev 깔때기 결과를 본 뒤 **조건부**로.

### 1.4 현재 아키텍처
```
영상 ─SAM3(8fps 추적, 1/4 마스크)─┐
     ─MoGe-3 (4fps + 사건 주변 dense, 깊이 점)─┤  raw cache  work_v1b/raw/<vid>.pkl.gz
     ─RAFT (기하 프레임 간 flow)────────────────┤  (DINOv2는 링크 시에만, 임베딩 미저장)
     ─SAM crop re-check (영상당 8회)────────────┘
                 │
   후보 생성 (matter/context.py candidates_and_context)      ← 확장 영역
   D = 가시 run 끝, A = run 시작(>0.25 s), R = 가림 해제 후 1 s 부재
                 │
   Physical Context Vector C (40 = 35 + 결측 비트 5)          ← 핵심
                 │
   Verification Head (matter/pilot.py PilotModel)
   logistic(L-BFGS) / MLP(32, 조기종료) ; 비교군: diag/shrink/GMM Gaussian(CN 정상 밀도), history_only, v2_cvp, rule_v1b, missing_only, type_len_only, supervised_history, supervised_cnp
                 │
   출력: violation score s (연속) · evidence reliability r (비학습) · evidence record (판정 아님)
   선택적 예측: r 하위 q% 보류 (Unknown 클래스 없음)
```

### 1.5 Physical Context Vector (현재 40열; `matter/context.py FEATURES`, `GROUPS`)
| 군 | 특징 | 출처 |
|---|---|---|
| spatial (14) | ov_at, ov_hand_at, ov_trend_pre, ov_post_mean, free_post, border_dist, outward_motion, occ3d_front, occ3d_depth_diff, occluder_approach, depth_missing*, occluder_missing*, flow_out_pre, rel_flow_occ | SAM 마스크 겹침, box, MoGe 깊이, RAFT |
| temporal (10) | speed_pre, run_len_pre, gap_len, returns_post, t_return, reseg_max, reseg_missing*, flow_mag_pre, cam_flow, flow_missing* | SAM, recheck, RAFT |
| relational (9) | hand_ov_pre, hand_ov_post, comotion, inside_hand_pre, hand_leaves_post, container_pre, container_vis_post, stream_present, hand_missing* | SAM (손·용기·물줄기 트랙) |
| identity (7) | same_noun_start_post, same_noun_start_dist, same_noun_overlap_gap, relinked_near, n_same_noun_alive, area_ref, size_ratio_first | SAM 동일 명사 트랙, link_score |
`*` = 결측 비트(`MISSING_BITS`). `pilot.SOURCE` = {moge 3, raft 5, recheck 2, link 1, sam 29, dino 7}. `FEATURE_SETS` = base35 / base+raft(40) / base+dino(42) / base+raft+dino(47). DINO 7열(`DINO_FEATURES`)은 69가 `candidates_<split>_dino.pkl`을 만들 때만 붙는다(GPU).

**전이 종속 8열**(오라클 표에서 정의가 깨짐 → §4 T08에서 연속 특징으로 대체): run_len_pre, gap_len, returns_post, t_return, reseg_max, reseg_missing, same_noun_overlap_gap, size_ratio_first. 나머지 32열은 (트랙, 시점)만으로 계산 가능.

### 1.6 각 모델의 역할
- **SAM 3**: 캡션 명사 프롬프트로 추적 → 가시성·마스크·box. 손/수도꼭지/물줄기 등 `EXPLAINERS`는 판정 대상이 아니라 맥락.
- **MoGe-3**: 깊이 점 → 가림체가 앞에 있는가(occ3d_*). 가려지지 않은 마지막 기하 프레임에서 측정.
- **RAFT**: 기하 프레임 간 흐름 → 물체 속도/바깥 방향/카메라 흐름/가림체 상대 흐름.
- **DINOv2**: (현재) 트랙 링크 시 외관 유사도. (계획) SAM 마스크가 유지돼도 **정체성이 바뀌었는지**를 재는 외관·정체성 일관성 시계열 + 맥락 열 7개.
- **VideoMAE**: 과거 영상 단위 베이스라인(M0). 윈도 logit(M2/M4)은 e3 체크포인트가 dev를 학습해 **누수** → 파일럿에서 N/A(검수 I-02).

### 1.7 학습 기반 Verification Head, Score / Reliability / Record
- `PilotModel(name, features, seed, C, normal_set)`: fit/score/save/load. 표준화 통계는 첫 fit 데이터(밀도=CN 정상, 지도=fold-train)에서; sd 하한 0.05, z ±10 클립.
- 지도 heads: `supervised`(가중 BCE+L2, L-BFGS, 반복별 로그), `mlp`(torch 32 hidden, AdamW, 내부 10% 장면 조기종료, epoch별 train/val BCE·AUROC). 체크포인트 `training_logs/<model>/fold_k/seed_s/best_checkpoint.joblib` + `log.json`.
- **Violation score**: 지도 = logit; 밀도 = 유형별 train-normal 중앙값/MAD로 표준화한 NLL(I-14). 높을수록 위반.
- **Evidence reliability r** (`evidence_reliability`, 비학습, 0..1): mean(깊이 관측(가림체 있을 때만), recheck 있음, flow 있음, 동일 명사 모호성 없음, run 길이≥0.5 s). 보류(selective) 전용. 확률이 아님 → 논문에서는 "evidence coverage score"로 부를 것.
- **Evidence record** (`evidence_record`): 사람이 읽는 증거 요약(가림/이탈/재배치/상호작용/추적). 판정 아님.

---

## 2. Current State

### 2.1 구현된 코드 (저장소 기준)
| 파일 | 상태 | 비고 |
|---|---|---|
| `matter/context.py` | 완료+검수 수정 | 후보·40특징·라벨(`match_gt`)·`cause_label`·`step_table` |
| `matter/pilot.py` | 완료+검수 수정 | 모델·지표·τ(`tau_inner_oof`)·bootstrap(단일/paired)·셔플·신뢰도·선택적 지표·로그 |
| `scripts/_common.py` | `smoke_subset` 추가 | 61/62/60 공통 표본 |
| `scripts/60_hand_probe.py` | 새 파일, 합성 데이터만 확인 | 손 특징 0 진단 |
| `scripts/61_pilot_audit.py` | 동작 | 깔때기 4단계(6단계 확장은 T04) |
| `scripts/62_pilot_context.py` | 동작+I-04 반영 | `candidates_<split>.pkl`, `steps_<split>.npz`, `timing_<split>.json` |
| `scripts/63_pilot_sheet.py` | 동작, **I-17 미수정** | 시트에 stratum/subset 열이 노출됨 |
| `scripts/64_pilot_models.py` | 동작+검수 수정 | `--table candidates|oracle`, `--allow-vm-leak`, paired_bootstrap.csv |
| `scripts/65_pilot_report.py` | 동작+I-16 | `--table`, 표본 부족 표기 |
| `scripts/66_pilot_human_eval.py` | 동작 | 사람 시트 결과 |
| `scripts/67_pilot_viz.py` | 동작, **I-18 미수정** | fold_0 체크포인트로 설명 |
| `scripts/69_dino_context.py` | 코드만(GPU 미실행) | `--fake` CPU 스탠드인 |
| `scripts/45_m0_sliding.py` | `--split dev` 허용(경고) | M2/M4는 누수 상태 |
| `scripts/audit_smoke_checks.py` | 검수자 제공, 저장소에 복사 | 읽기 전용 점검 A–G |
| `tests/audit/test_audit_pilot.py` | 32 passed, 1 xfailed | 검수 테스트(이슈 수정 확인) |
| `tests/test_context.py`, `tests/test_pilot.py` | 5 passed | |
| 전체 `tests/` (audit 제외) | 187 passed (6:40, 인수인계 커밋 기준) | T02에서 재실행해 확인 |

### 2.2 구현되지 않은 것
- `context_at(P, cfg, track_k, t_star)` 인터페이스(T08), `scripts/70_oracle_context.py`(T09), `scripts/68_gt_miss_viz.py`(T06), `scripts/69b_dino_timeline.py`(T15), 61 깔때기 6단계 확장(T04), 63 블라인드 시트/이중 주석/κ(I-17, T21), 67 fold별 체크포인트·MLP attribution(I-18, T18), comotion 카메라 보정(I-20), 후보 생성 확장(T22, 조건부), `run_unseen.sh`·freeze 파일(T23).

### 2.3 코드 검수 결과와 이슈별 상태
검수 보고서 `docs/MATTER_CODE_AUDIT_REPORT.md`(CONDITIONAL GO). 수정 상태는 `docs/CODE_FIX_LOG.md` 표가 **유일한 진실**이다. 요약: P0 I-01 수정, I-02는 N/A 유지+`--allow-vm-leak`; P1 I-03~I-16, I-19, I-21 수정; **미수정** I-17, I-18, I-20(xfail), I-24~I-29(P2).

### 2.4 60편 파일럿 결과 (2026-12-12 새벽, 서버, 수정 전 코드)
- 실행: 61/62 `--limit 60`, 64 `--folds 3 --fast`, 65. 62: 60편 47 s(**0.8 s/영상**, RSS 595 MB). 64: 21 s. roundtrip 전부 일치.
- **표본 구성 문제**: 61은 `head(60)`(P 42편), 62는 층화(P/HN/CN 20편씩)로 **다른 영상**을 뽑았고, 62의 60편은 **생성기 Hailuo 2.3 하나뿐**(I-19). 지금은 둘 다 `smoke_subset`(round-robin)으로 통일됨.
- **깔때기 (61, P 42편, 전문가 사건 44 = V1 26 / V2 18)**: 명사가 judged 트랙에 있음 26(59%) → 그 명사의 같은 종류 가시성 변화가 ±0.5 s 안에 있음 **9(20.5%)**(V1 5/26, V2 4/18) → 동일 명사 트랙 ≥2개로 모호 12(27%).
- **후보 표 (62, 60편)**: 273개(P 101, HN 65, CN 107; R 0개). 라벨 normal 243 / unknown 28 / **violation 2**. 휴리스틱 원인: tracker_miss 64, occlusion_noreturn 57, other 53, occlusion_return 34, exit 26, container 9. 후보 있는 영상 39/60.
- **모델 수치는 양성 2개로 계산 → 성능 결론 불가(표본 부족)**. 예: missing_only AUROC 0.92, rule_v1b 0.74, supervised 0.69, mlp 0.41 — 전부 무의미. Go/No-Go 6개 FAIL = "판정 불가"로 기록.
- diag/shrink Gaussian val NLL 1e13(상수 특징 표준화 폭발) → sd 하한·클립으로 수정됨.
- 전문가 시점 ±1 s 안 다른 명사 후보 28개가 unknown으로 빠짐.

### 2.5 후보 재현율 문제 (가장 중요한 발견)
전문가가 소멸을 적은 시점에 SAM 마스크가 **그대로 살아 있는 경우가 ~80%**. 원인 후보: 생성 영상의 "소멸"이 트랙 끊김이 아니라 형태 변화/정체성 변화/다른 영역 추적으로 나타남, 또는 전문가 시점 불일치, 일시적 가림. **가정하지 말고 T06(68 시각화)으로 사람이 분류**. 핵심 검증(T08–T12)은 이 문제와 **독립적으로 진행**한다.

### 2.6 손 특징 0 문제
60편에서 hand_ov_pre/comotion/inside_hand_pre가 모두 0, `hand_missing` 80–100%. 손 트랙이 거의 없거나(캡션 프롬프트에 손이 없으면 추적 안 함), 손 마스크 해상도가 달라 `_iou_cover`가 조용히 0을 주는 것 중 하나. **미확인** → T07(`60_hand_probe.py`).

### 2.7 양성 부족·라벨
- 모든 라벨은 weak: 전문가 문장은 LLM 추출(감사 32문장 정확도 0.719), HN κ 0.39; normal(P)는 전문가 시점 ±1 s 밖일 뿐 확정 정상 아님(**weak negative**로 표기); 휴리스틱 원인은 특징과 순환.
- 양성 < 20이면 AUROC/AP/Go-No-Go를 "표본 부족"으로만 기록(65가 자동 처리). 20 이상이어도 scene 수·CI·fold별 양성 수를 함께 보고.

### 2.8 신뢰할 수 있는 기존 결과 / 재실행 필요
| 결과 | 상태 |
|---|---|
| 진단 47/48/50/52/53/55(VideoMAE 0.654 val, 캡션 TF-IDF 0.739, 장면 내 0.52, 전문가 물체 63% 캡션 밖, 시점 적중 4.8%, in_hand P 13.9% vs HN 4.5%) | 신뢰 가능(수정 범위 밖) |
| 60편 파일럿 모델 수치 | **폐기**(표본 부족 + 수정 전 코드). 깔때기·속도·메모리 수치만 참고 |
| raw cache `work_v1b/raw` | 보존·재사용 (수정 범위 밖) |
| RAVE/v1b 규칙 결과(44 등) | 과거 베이스라인으로만 |

### 2.9 저장소·서버 상태
- GitHub: `mcguiver909/matter`(private). 사용자가 직접 push해 왔음. Claude Code는 **로컬 커밋은 해도 되고, push는 사용자가 허용한 경우에만**(§5 D-Git).
- 데스크톱(Windows): `C:\Users\강혜진\Downloads\inspect_PhysionLabs__Physion-Eval\matter` — 이 인수인계 커밋까지 반영.
- 서버(Linux, GPU RTX 3090×4, 공유): `~/ghj/matter` = `/home/csdf/ghj/matter`, `conda activate matter`, `git pull`로 동기화. **미확인**: 인수인계 시점의 서버 HEAD(사용자가 pull해야 함).
- 환경 변수(서버): `export S="--set paths.videos=/home/csdf/ghj/data/physion_eval/videos paths.metadata=/home/csdf/ghj/data/physion_eval/all_metadata_with_caption.json measure.level_channel_split=true measure.material_source=noun_table"` ; 작업 디렉터리는 `paths.work=./work_v1b`를 `$S` 뒤에 추가. (`configs/default.yaml` 기본 `./work`에는 raw가 **없음**(미확인) — 반드시 `work_v1b`.)
- 어느 쪽에서 실행 중인지 판별: `test -d /home/csdf/ghj/matter`이면 서버. 서버가 아니면 raw·영상이 없으므로 코드 수정+합성 테스트까지만 가능.

### 2.10 캐시·체크포인트 위치 (서버, `~/ghj/matter/work_v1b/`)
- `raw/<video_id>.pkl.gz` — SAM/MoGe/RAFT/recheck(**삭제·덮어쓰기 금지**)
- `videos.pkl`, `statements_llm.pkl`(전문가 문장; **팀 내부**), `results/`(과거 규칙·VideoMAE 결과; 보존)
- `videomae/e3/`(체크포인트; 보존), `pilot/`(파일럿 산출물: candidates_dev.pkl, steps_dev.npz, timing_dev.json, audit_dev.md, results/, training_logs/, MATTER_PILOT_RESULTS.md). **미확인**: 60편 산출물이 아직 `pilot/`에 있음 → T03 전에 `pilot_bak_<date>/`로 복사.
- 영상: `/home/csdf/ghj/data/physion_eval/videos/`, 메타 JSON 같은 상위 폴더. HF 토큰 파일 `~/ghj/.hf`가 남아 있을 수 있음 → **읽지 말고 건드리지 말 것**(사용자가 지움).
- 데이터셋 문장은 공개 저장소에 해시로만. `statements_llm.pkl`, `miss_review.csv`, 자연 님 CSV는 커밋 금지.

---

## 3. Agreed Decisions (변경 금지)
1. 연구 질문은 §1.1 하나. 새 RQ 추가 금지, 핵심 방법론 변경 금지.
2. Rule-based로 회귀하지 않음. `rule_v1b`는 베이스라인(M0, "v1b-like 근사"로 표기)일 뿐.
3. Physical Context Vector + 학습 기반 Head 유지. 밀도(Gaussian/GMM)는 비교군.
4. Candidate generation과 Context verification 분리. 평가 이름 3종(§1.3) 혼용 금지.
5. Candidate-independent(GT-time-conditioned) 검증을 자동 후보 검증보다 **우선**.
6. 자동 탐지는 확장 실험. 후보 생성 확장은 전체 dev 깔때기 확인 후 조건부(T22), 규칙 수십 개 추가 금지 — 연속 변화 점수/학습 기반 후보.
7. RAFT·DINOv2 추가 기여도는 4-way(base35/+RAFT/+DINO/+both) 동일 후보·fold·head로 검증. 단계적(먼저 대표 사례 유효성, 그다음 전체 추출).
8. 정상·위반 표본 선정 방식 통제: 위반(전문가 시점)과 같은 방식으로 정상도 (객체+시점)으로 지정. 어려운 정상(실제 변화 있음: CN 가림/이탈/추적 실패)을 핵심 평가에, CN 무작위 시점은 쉬운 대조군으로 별도, P 영상의 전문가 시점 ≥2 s 떨어진 표본은 weak negative. 유형 대응: 정상 가림↔가림 후 소멸, 정상 이탈↔비정상 소멸, 정상 외관 변화↔정체성 상실, 정상 이동↔비정상 변화, 추적 실패↔실제 소멸. 가능한 한 scene·생성기·객체 유형·전이 유무 통제.
9. Unknown은 물리 클래스가 아니라 **선택적 예측(보류)**. r 하위 q% 보류 곡선으로 보고. 보류된 위반은 miss로 센다.
10. 전문가 문장·판정·종류(D/A/R 여부가 GT에서 유도된 것)는 **모델 입력 금지**. 라벨에만.
11. 시각화·Explainability: 증거 카드(67), GT-miss 카드(68), DINO 시계열(69b). 카드는 설명 자료이지 성능 근거가 아님.
12. Test 동결: test 라벨·결과 읽지 않음(62/64 assert; 44는 freeze 없이 거부). 기존 결과 파일·캐시 수정 금지. RAFT/DINO 코드·캐시 삭제 금지.
13. 양성 < 20 → 표본 부족. ≥20이어도 "충분"이라 단정하지 않고 scene 수·CI·fold별 양성 수 보고.
14. 사람 주석(혜진·자연)은 독립 작업: 모델 점수 비공개, 시트 블라인드, 20% 이중 주석 + κ. 사람 라벨 성능과 weak-label 성능 분리 보고.
15. 기존 코드·캐시 보존, 새 결과는 새 경로에. 실패 실험도 보존.

---

## 4. Autonomous Execution Tasks (의존성 순서)

공통: 서버에서 `cd ~/ghj/matter && conda activate matter && git pull` 후 `$S` 설정, 모든 명령에 `$S paths.work=./work_v1b`. 결과 경로는 `work_v1b/pilot/...`. 각 작업 시작·끝에 `docs/EXECUTION_PROGRESS.md` 갱신(§7). 예상 비용은 60편 0.8 s/영상 실측 기준.

### T01 — 코드 검수 잔여 수정 (코드, CPU)
- 목적: 인수인계 커밋에 남은 미수정 항목 중 실험 해석에 필요한 것 처리.
- 선행: 없음. 파일: `scripts/63_pilot_sheet.py`(I-17), `scripts/64_pilot_models.py`·`matter/pilot.py save`(I-24 메타데이터: git commit, fold scene hash, label rule version, τ), `matter/context.py`(I-29 `end_censored` 비트 — **FEATURES에 넣지 말고** 별도 열로 추가해 schema 유지), 주석 정정(I-26/27).
- 방법: 63 → 주석용 시트는 `video_id, cand_id, kind, t, 프레임 경로`만; 키 파일 `sheet_<split>_key.csv`에 stratum/subset/generator/heuristic_cause; 20% 행을 두 번째 주석자용 `sheet_<split>_B.csv`로 복제; 66에 Cohen's κ. I-24 → `PilotModel.save(extra=...)`에 `git rev-parse HEAD`(실패 시 "unknown"), `hashlib.sha1` of sorted train scenes, `LABEL_RULE="match_gt_v2_one_rep"`, τ.
- 명령: `python -m pytest -q tests/audit tests/test_pilot.py tests/test_context.py`
- 성공: 32 passed + 1 xfailed 유지, 새 테스트 추가 시 통과. 실패 시: `CODE_FIX_LOG.md`에 원인 기록 후 해당 항목 보류, T02로.
- 비용: < 10분. 저장: 코드, `docs/CODE_FIX_LOG.md`.

### T02 — Audit test + 회귀 테스트
- 선행: T01. 명령: `python -m pytest -q -p no:cacheprovider tests` (전체, 약 7분) 와 `tests/audit` 별도.
- 성공: audit 32 passed/1 xfailed; 전체 suite 187 passed (인수인계 시점과 동일해야 함 — 실패가 있으면 실패 테스트 파일을 읽어 원인 기록, `git stash`로 확인하지 않음).
- 다음: 통과 시 T03. 저장: `docs/EXECUTION_PROGRESS.md`에 결과 줄.

### T03 — 실제 데이터 smoke test (동일 표본, 서버, CPU)
- 목적: 수정 코드가 실제 raw에서 끝까지 도는지, 61/62가 같은 60편을 보는지.
- 선행: T02, 서버. 먼저 `cp -r work_v1b/pilot work_v1b/pilot_bak_$(date +%m%d)` (있으면).
- 명령:
```
python scripts/60_hand_probe.py $S paths.work=./work_v1b --raw raw --split dev --limit 60
python scripts/61_pilot_audit.py $S paths.work=./work_v1b --raw raw --split dev --limit 60
python scripts/62_pilot_context.py $S paths.work=./work_v1b --raw raw --split dev --limit 60
python scripts/audit_smoke_checks.py --repo . --cand work_v1b/pilot/candidates_dev.pkl --raw work_v1b/raw --videos work_v1b/videos.pkl --out work_v1b/pilot/audit_smoke.md
python scripts/64_pilot_models.py $S paths.work=./work_v1b --split dev --folds 3 --fast
python scripts/65_pilot_report.py $S paths.work=./work_v1b --split dev
```
- 성공: 61의 영상 집합 = 62의 영상 집합(생성기 ≥4종); audit_smoke D의 flow 배율 median 1.0, share≠1 = 0%; C의 recheck 불일치율 기록; 64 roundtrip 전부 ok; 65가 "INSUFFICIENT SAMPLE"을 찍음(정상). 실패 시: traceback 전체를 `BLOCKERS_AND_DECISIONS.md`에, 합성 데이터(`tests/test_context.py`의 raw 생성기)로 재현 시도.
- 비용: 5분. 저장: `work_v1b/pilot/` (smoke 결과는 T05 전에 `pilot_smoke_<date>/`로 옮길 것).

### T04 — 전체 dev recall funnel 6단계 (61 확장, 서버 CPU)
- 목적: 후보 재현율 병목을 P 전체(1,268편)에서 확정.
- 선행: T03. 파일: `scripts/61_pilot_audit.py`.
- 방법: 깔때기 열 추가 — (1) GT 사건 수(V1/V2), (2) 전문가 명사(동의어 그룹)가 **프롬프트 목록**(`P["prompts"]`)에 있음, (3) judged 트랙 존재, (4) ±0.5 s 같은 종류 가시성 변화 존재, (5) 62의 `candidates_dev.pkl`에서 그 사건에 violation 라벨이 붙음(`gt_idx`), (6) 64 `models.csv`의 fold별 `n_viol_train/n_viol_val`. (5)(6)은 파일이 있으면 읽고 없으면 "not run". 생성기별·패턴별(V1/V2) 분해 표 추가. 60편의 "9 vs 2" 차이를 같은 영상 집합에서 재계산해 설명란에 기록.
- 명령: `python scripts/61_pilot_audit.py $S paths.work=./work_v1b --raw raw --split dev` (limit 없음; raw 압축 해제가 대부분, ~25–35분).
- 성공: `work_v1b/pilot/audit_dev.md`에 6단계 표. 실패 시: raw 누락 수 확인(`raw missing`), 누락이 >5%면 기록하고 계속.
- 다음: T05와 병렬 가능(읽기 전용). 비용: ~30분 CPU.

### T05 — 전체 dev Context 추출 (62, 서버 CPU)
- 선행: T03. 명령: `python scripts/62_pilot_context.py $S paths.work=./work_v1b --raw raw --split dev` (2,541편 × 0.8 s ≈ **35분**, RSS < 1 GB).
- 출력: `candidates_dev.pkl`(후보×(40특징+라벨+gt_idx+gt_n_match+cause)), `steps_dev.npz`, `timing_dev.json`.
- 성공: 영상 수 = dev P+HN+CN(약 2,541; 정확한 수는 `videos.pkl` 기준, raw missing 포함 기록); 라벨 분포 기록(violation 수 **n_pos**); `audit_smoke_checks.py` A–G 재실행해 `audit_smoke_full.md`.
- 실패 시: 특정 영상에서 예외 → try/except로 건너뛰고 video_id를 `BLOCKERS`에, 전체 중단 금지.
- 다음: n_pos < 20이면 §5 D-양성부족 적용(T11은 돌리되 "표본 부족" 표기); T06/T07/T08 진행.

### T06 — GT-miss 사례 시각화 (68 신규, 서버 CPU, 영상 필요)
- 목적: 전문가 사건 중 "트랙은 있으나 ±0.5 s 가시성 변화 없음"(60편에서 17/26)을 사람이 분류할 수 있게.
- 선행: T04(목록). 파일: `scripts/68_gt_miss_viz.py` 신규. 참고: `scripts/67_pilot_viz.py`(프레임 읽기·SAM overlay 코드 재사용), `scripts/53_track_timeline.py`.
- 방법: 사건마다 PNG 1장 — 상단: 전문가 시점 t* 기준 −1, −0.5, 0, +0.5, +1 s 원본 프레임 + 같은 명사 **모든** 트랙 마스크(트랙 ID별 색, obj_id 표기); 하단: 트랙별 면적 시계열, box 중심 이동량, link_score, 동일 명사 트랙 수, t*(세로선)과 ±0.5/±1 s 창, 보조 숫자(면적비 t*+0.5/t*−0.5, 이동량). 전문가 문장 원문은 PNG 제목에만(모델 입력 아님). 분류는 **자동으로 하지 않는다**. `gt_miss_review.csv` 템플릿: `video_id, gt_idx, noun, t_star, cause ∈ {tracked_elsewhere, morphing, identity_change, temporary_occlusion, label_mismatch, other}, note`(빈 칸).
- 명령: `python scripts/68_gt_miss_viz.py $S paths.work=./work_v1b --raw raw --split dev --limit 60` (먼저 60편으로 확인) → 전체는 `--max 150`(무작위 표본, seed 0).
- 출력: `work_v1b/pilot/gt_miss/<video_id>_<gt_idx>.png`, `gt_miss_review.csv`. 성공: PNG가 열리고 마스크가 프레임과 정렬(1/4 마스크 nearest 확대). 비용: 사건당 ~2 s.
- 다음: **사람 주석 대기 항목 H1**(§4 말미).

### T07 — 손 특징 0 분석 (서버 CPU)
- 선행: T03(60 실행 결과). 파일: `scripts/60_hand_probe.py` 출력 + 필요 시 `matter/context.py`.
- 판단: (a) 마스크 shape이 손과 물체에서 다르면 → `_union_at`/`_iou_cover`에 리사이즈(nearest) 추가, 회귀 테스트 추가; (b) 손 트랙이 있는 영상이 적으면 → 프롬프트 생성 코드(`matter/perception/prompts.py`)에서 손이 언제 추가되는지 확인하고 사실만 기록(raw 재추출은 **승인 필요**, 하지 않음); (c) 손 마스크 프레임이 드물면 → `hand_missing` 정의를 "창 안에 손 마스크 없음"으로 바꾸고 기록. 결과를 `BLOCKERS_AND_DECISIONS.md`에.
- 비용: 분 단위.

### T08 — `context_at()` 분리·구현 (코드, CPU)
- 목적: 후보 생성과 무관하게 (트랙, 시점)에서 맥락 벡터 계산.
- 선행: T02. 파일: `matter/context.py`, `tests/test_context.py`.
- 방법: `candidates_and_context` 내부 클로저 `context(kind, t, ref_t, loc, box_ref, gap)`를 모듈 함수 `_context_core(P, cfg, k, t, ref_t, loc, box_ref, gap, kind)`로 끌어내고(동작 동일 — 기존 테스트로 회귀 확인), 새 공개 함수:
  `context_at(P, cfg, k, t_star_s, direction="vanish"|"appear") -> dict`:
  - ref_t: vanish = t* 이전(포함) 마지막 가시 프레임(없으면 None → 결측 기록), appear = t* 이후 첫 가시 프레임. 등장/소멸의 reference frame 정의를 docstring에 명시.
  - gap: ref_t 뒤(앞) 부재 run이 있으면 그것, 없으면 None.
  - 기존 32열(전이 비종속) 그대로 + **전이 종속 8열 제외** + 연속 특징 추가: `vis_pre_frac`(t*−1 s~t* 가시 비율), `vis_post_frac`, `area_ratio_post_pre`(+0.5 s/−0.5 s 면적, 둘 중 0이면 결측 비트 `area_missing`), `area_min_post`, `box_jump`(t* 전후 중심 이동), `absent_after_s`(t* 뒤 첫 부재까지 시간, 없으면 1 s 캡 + `no_transition` 비트), `transition_within_0_5s`(가시성 전이 유무 — **shortcut 검증용 열이므로 모델 입력에서 제외하고 별도 열로 저장**).
  - "전이 없음"과 "결측"을 구분: 비트 이름을 다르게(`no_transition` vs `*_missing`). pre/post 창은 1 s로 통일. 정상·위반 동일 함수·동일 창.
  - 특징 목록을 `ORACLE_FEATURES`로 따로 정의(기존 `FEATURES`와 **schema 다름** → 64는 `--table oracle`에서 `ORACLE_FEATURES` 사용, 체크포인트는 `pilot/oracle/training_logs/`).
- 테스트: 합성 raw에서 (1) 전이가 있는 트랙에 대해 `context_at`의 32열 == `candidates_and_context`의 같은 열, (2) 전이 없는 트랙에서 `no_transition=1`, `*_missing=0`, (3) vanish/appear reference frame.
- 성공: 테스트 통과, 기존 5+32 테스트 유지. 비용: 코드.

### T09 — Candidate-independent 데이터 구성 (70 신규, 서버 CPU)
- 선행: T05, T08. 파일: `scripts/70_oracle_context.py`.
- 양성: dev P의 전문가 사건(V1→vanish, V2→appear)마다 명사(동의어)와 일치하는 judged 트랙 중 t*에서 가장 가까이 살아 있는 트랙 **1개**(`t*` 포함 가시 run이 있으면 그것, 없으면 |t*−마지막 가시|가 최소) → 행 1개, `gt_n_tracks`(동일 명사 트랙 수)·`ambiguous`(≥2) 기록. **사건당 양성 1행**(중복 금지). 프롬프트에 명사가 없는 사건은 행 없음(깔때기 2단계에서 세어짐).
- 정상(유형별로 `neg_type` 열):
  - `cn_hard`: CN judged 트랙의 실제 가시성 전이 시점(62의 D/A와 같은 정의) — 핵심 대조군. 휴리스틱 원인(`cause_label`)도 기록해 §3-8 유형 대응 표(가림↔…)에 쓴다.
  - `cn_easy`: CN judged 트랙 + 무작위 시점(가시 run 안, seed 0) — 별도 보고.
  - `p_weak`: 같은 P 영상·같은 트랙, 전문가 시점에서 ≥2 s 떨어진 무작위 시점 — **weak negative** 표기, 핵심 AUROC에서 제외하고 보조 보고.
  - 가능한 한 scene·생성기 대응: `cn_hard`는 양성과 같은 생성기 비율로 층화 표본(총 양성×5 이내).
- 라벨 입력 금지 확인: 행에 들어가는 전문가 정보는 (트랙 선택, t*)뿐. 문장·종류·판정 열은 저장하되 `LABEL_COLS`로 분리해 64가 읽지 않게 assert.
- 출력: `work_v1b/pilot/oracle_dev.pkl` (`ORACLE_FEATURES` + `label` + `neg_type` + `transition_within_0_5s` + 메타). 명령: `python scripts/70_oracle_context.py $S paths.work=./work_v1b --raw raw --split dev`. 비용: ~10분.
- 성공: 양성 수 = 깔때기 3단계 수(명사가 judged 트랙에 있는 사건), `ambiguous` 비율 기록. 다음: T10.

### T10 — 정상 대조군·weak label 검증 (CPU)
- 선행: T09. 파일: `scripts/71_oracle_checks.py`(신규, 읽기 전용).
- 검사: (1) `transition_within_0_5s`만으로 violation vs cn_hard AUROC(= shortcut 상한; 0.5에 가까워야 함), (2) `no_transition`·`reseg_missing` 등 비트만의 logistic AUROC(missing_only), (3) 생성기별·scene별 양성/정상 분포, (4) 유형 대응 표(cn_hard의 cause × 양성 패턴), (5) `ambiguous` 행 제외 시 수 변화.
- 출력: `work_v1b/pilot/oracle/checks.md`. 성공: 표가 나옴. (1)이 >0.7이면 `BLOCKERS`에 "가시성 전이 shortcut 위험" 기록하고 T11에서 `transition_within_0_5s`로 층화한 AUROC를 추가 보고.

### T11 — Logistic / MLP 학습 (서버 CPU; oracle 표 + 자동 후보 표)
- 선행: T09(oracle), T05(candidates). 명령:
```
python scripts/64_pilot_models.py $S paths.work=./work_v1b --split dev --table oracle --folds 5 --boot 300
python scripts/64_pilot_models.py $S paths.work=./work_v1b --split dev --table candidates --folds 5 --boot 300
python scripts/65_pilot_report.py $S paths.work=./work_v1b --split dev --table oracle
python scripts/65_pilot_report.py $S paths.work=./work_v1b --split dev --table candidates
```
- 64의 `--table oracle` 지원은 경로만 되어 있고 **특징 목록 전환(`ORACLE_FEATURES`)·`neg_type` 처리(핵심 지표는 violation vs cn_hard; cn_easy/p_weak는 별도 열)·v2_cvp/rule_v1b 제외**를 T08/T09에서 추가해야 한다.
- 출력: `pilot/oracle/results/{models.csv, ablation.csv, bootstrap.csv, paired_bootstrap.csv, features.csv, oof_scores.pkl, roundtrip.json}`, `training_logs/`. 비용: 후보 수에 따라 10–40분(inner-OOF τ가 모델당 9회 재학습).
- 성공: roundtrip 전부 ok, `tau_method=inner_oof`, fold별 `n_viol_val` 기록. 양성 < 20 → 보고서가 표본 부족 표기(성능 해석 금지).

### T12 — Visibility-only vs Full Context 통제 실험
- 선행: T11. 이미 64에 포함: `supervised_history`(HISTORY 4열) vs `supervised`(전체), `type_len_only`, `missing_only`, 군 제거/단독/셔플, `PAIRS` paired bootstrap. 추가로 oracle 표에서는 `supervised_vis`(가시성·면적 연속 특징만: vis_*_frac, area_*, box_jump, absent_after_s)를 행으로 추가(T08에서 `VIS_FEATURES` 정의).
- 보고: 65 §9b paired CI(supervised − supervised_history/vis). 성공 조건 아님 — 결과를 그대로 기록. "맥락 이득"은 paired CI 하한 > 0 일 때만 문장으로 쓸 수 있음.

### T13 — Train/Val Loss 기록·모든 Head 저장 확인
- 선행: T11. 확인: `training_logs/<model>/fold_k/seed_0/log.json`(logistic 반복별 objective, MLP epoch별 train/val BCE·AUROC), `best_checkpoint.joblib` 존재, roundtrip ok. 그림: `scripts/72_training_curves.py`(신규, matplotlib) → `pilot/<table>/figs/curves_<model>.png`(fold별 선). 비용: 분.

### T14 — Scene-level paired bootstrap
- 선행: T11. 이미 64가 `paired_bootstrap.csv` 생성(`PAIRS`). 추가: oracle 표에서 `neg_type` 별 paired(위반 vs cn_hard / cn_easy / p_weak). 65에 표. 보고 시 scene 수·양성 수 병기.

### T15 — DINOv2 appearance similarity (GPU, 서버)
- 선행: T06의 사례 목록(대표 실패 10 + 정상 대조 10), T09. 파일: `scripts/69b_dino_timeline.py`(신규), `scripts/69_dino_context.py`(확장).
- 방법: DINOv2(링크에 쓰던 것과 같은 가중치, `HF_HUB_OFFLINE=1`) 로 트랙 crop을 1/8 s마다 임베딩. **reference 구간** = 그 트랙의 가시 run 중 (가림 <0.2, 면적 ≥ run 중앙값의 0.5, 길이 ≥ 0.5 s)인 **가장 긴 안정 구간**(영상 첫 1 s 고정 아님); 정상·위반 동일 규칙. 시계열: cosine(현재, reference 평균), patch similarity map(reference 패치 평균 vs t* 프레임 패치). PNG(69b): SAM 가시성 타임라인·면적·형태(마스크 IoU t−k↔t)·DINO 유사도·RAFT 흐름 크기·프레임·t*. 유효성(위반에서 유사도 하락이 보이는가)을 **사람이** 확인(대기 H2) → 전체 표본에 69로 추출(`oracle_dev_dino.pkl`, `candidates_dev_dino.pkl`).
- 명령: `HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=<빈 GPU> python scripts/69b_dino_timeline.py $S paths.work=./work_v1b --cases work_v1b/pilot/gt_miss/cases.csv`. GPU 선택: `nvidia-smi`로 사용 중이 아닌 카드 1장만. 다른 연구원 프로세스가 있는 카드 사용 금지. GPU 불가 시 `--fake`로 코드 경로만 확인하고 대기.
- 비용: 사례 20 × 50프레임 → 분 단위; 전체 추출 수천 후보 × 16프레임 → 1 GPU 10–30분.

### T16 — RAFT/DINO 추가 기여도 비교
- 선행: T15 전체 추출. 64를 다시 돌리면 `set_base35/base+raft/base+dino/base+raft+dino` 행과 `minus_src_*`가 자동 생성(oracle은 `ORACLE_FEATURES` 기준 세트 정의 필요). 65 §7b 표 + paired CI(세트 간). 결과는 그대로 기록.

### T17 — VideoMAE 비교의 저비용 대안 (조건부)
- 선행: T11. e3 체크포인트는 dev 누수(I-02). 대안 우선순위: (a) **하지 않음**(기본): 보고서에 "VideoMAE 윈도 비교는 fold 재학습 없이는 불가"로 명시, 과거 영상 단위 M0 0.654 val만 인용. (b) 시간이 남고 GPU 1장이 ≥2시간 비면: `scripts/09b_crossfit_features.py`의 fold 구조를 64의 scene fold와 **동일하게** 맞춰 재학습 후 45로 윈도 logit → `--allow-vm-leak` 없이 사용. (b)는 **승인 필요 항목**(비용 큼) → `BLOCKERS`에 제안만.

### T18 — Context·Feature Attribution 시각화
- 선행: T11. 파일: `scripts/67_pilot_viz.py`. 수정(I-18): 사례별 OOF fold 번호를 `oof_scores.pkl`에 저장(64)하고 67이 그 fold 체크포인트로 coef×z 막대를 그림; MLP는 docstring의 IG 주장 삭제(미구현 명시) 또는 captum 없이 단순 gradient×input 구현. 명령: `python scripts/67_pilot_viz.py $S paths.work=./work_v1b --top 12 --model supervised --table oracle`(`--table` 추가 필요). 출력: `pilot/<table>/cards/`. 비용: 사례당 수 초(영상 디코딩).

### T19 — 결과 보고서 자동 생성
- 선행: T11–T16 중 완료된 것. 65가 `MATTER_PILOT_RESULTS.md`(표별)를 만든다. 추가: `scripts/73_final_summary.py`(신규) → `docs/PILOT_SUMMARY_<date>.md`: 깔때기 6단계, 두 표의 핵심 표(모델×지표, paired CI, 4-way, 셔플), 양성 수·scene 수, 표본 부족 여부, 그림 링크, 사람 주석 대기 목록, §8 체크리스트 자동 채움.

### 조건부·대기 작업
- **T20 (조건부)** 후보 생성 확장: T04 깔때기에서 4단계(±0.5 s 변화) ≤ 50%이고 T06 사람 분류에서 morphing/identity_change가 다수일 때만. 방법: `step_table` 확장 — 프레임별 [면적 변화율, 마스크 IoU(t−k,t), DINO 유사도 변화, flow 불일치(물체 flow vs box 이동), 깊이 변화]를 넣고 "전문가 시점 ±0.5 s"를 라벨로 한 작은 logistic/MLP → 피크를 후보로(NMS 1 s). 규칙 추가 금지. 자동 탐지 지표로만 보고. 비용: DINO 전체 프레임 임베딩(GPU 1–2시간) → **승인 필요**.
- **T21 (대기 H1)** 사람 주석: `gt_miss_review.csv`(68) — 혜진·자연. 20% 이중. 완료 후 `scripts/74_gt_miss_stats.py`로 분류 분포.
- **T22 (대기 H3)** 사람 시트(63 블라인드판, 100행 + 20 이중) → 66(κ 포함). "human-verified candidate evaluation"으로 명명(True-oracle 아님).
- **T23** 재현성 패키지: `run_unseen.sh`(unseen 영상 폴더 → raw 추출 → 70/64 체크포인트로 점수 → CSV), freeze 파일(`results/frozen_<date>.json`: 코드 해시, 특징 목록, τ, 체크포인트 경로), test는 freeze 후 **1회**만(사용자 승인 후).

---

## 5. Decision Rules (질문 없이 판단)
- **D-버그**: 명확한 구현 버그 → 고치고 `tests/`에 회귀 테스트 추가, `CODE_FIX_LOG.md` 기록. 수정이 특징 의미를 바꾸면 영향받는 표를 재실행(62부터인지 64부터인지 명시).
- **D-경로**: 데이터 경로 오류 → `configs/default.yaml`, `$S`, `work_v1b/` 실제 존재 여부(`ls`)를 확인해 명령의 override만 고침. config 파일 자체는 바꾸지 않음.
- **D-결측**: 일부 특징 결측(예: DINO 없음, flow 없음) → 결측 비트로 두고 원인 기록, 다른 특징으로 계속. 결측률 50% 넘는 특징은 보고서에 표시.
- **D-양성부족**: 양성 < 20 → 성능 결론 없음, 원인(깔때기 단계별 손실) 분석을 보고서에. 실험 자체는 돌려서 파이프라인 검증.
- **D-재현율**: 후보 재현율이 낮아도 핵심(oracle) 실험은 계속. 후보 확장은 T20 조건.
- **D-밀도**: Gaussian/GMM이 지도 모델보다 나쁘면 비교군으로만 보고, 지도 모델 중심.
- **D-개선없음**: Context가 visibility-only보다 안 나으면 → 특징 분포(features.csv), shortcut 검사(T10), 군 절제·셔플로 원인 분석을 보고서에. 특징을 라벨 보고 고르거나 라벨을 바꾸지 않음.
- **D-GPU**: 빈 GPU 없음 → CPU 작업(T04–T14) 먼저, GPU 작업은 대기 목록에.
- **D-실패**: 특정 실험 실패 → traceback·원인 기록, 의존하지 않는 작업 계속. 같은 명령 3회 이상 재시도 금지.
- **D-Git**: 작업 단위마다 로컬 커밋(메시지 영어, 이슈 ID 포함). push는 사용자가 "push해도 됨"을 남긴 경우에만; 없으면 커밋만 하고 `EXECUTION_PROGRESS.md`에 "push 대기".
- **D-서버 판별**: `/home/csdf/ghj/matter` 존재 → 서버(실험 가능). 아니면 코드+합성 테스트까지만.
- **D-승인 필요(하지 않고 기록만)**: raw 재추출, VideoMAE 재학습(T17b), DINO 전체 프레임 임베딩(T20), test 읽기, 패키지 설치/환경 변경, 1시간 넘는 GPU 작업, 기존 결과 삭제.
- **D-범위**: 새 RQ·새 아키텍처·규칙 추가는 하지 않음. 작은 구현 선택(창 크기 기본값, 그림 레이아웃, 파일 이름)은 자율.

---

## 6. Safety and Research Integrity (절대 규칙)
1. **Test 금지**: `split == "test"` 라벨·결과·영상 읽지 않음. 62/64/70의 assert 유지. 44는 freeze 없이 test 거부.
2. **raw cache** `work_v1b/raw/` 삭제·덮어쓰기 금지. `04_extract.py` 재실행 금지(승인 필요).
3. 기존 체크포인트(`videomae/`, `pilot_bak_*`, `training_logs/`)·결과(`results/`) 보존. 새 실행은 새 경로 또는 백업 후.
4. 다른 연구원의 프로세스·GPU·conda env를 건드리지 않음(`nvidia-smi`, `ps`로 확인 후 빈 카드만). `kill` 금지. **서버 재부팅 금지**.
5. 시스템·공유 패키지 환경 변경 금지(`pip install`도 승인 필요; `matter` env 안에서도).
6. 데이터 누수 금지: scene 단위 fold, 전문가 정보는 라벨에만, VideoMAE e3 logit은 누수 표기 없이 사용 금지.
7. 실행하지 않은 결과를 쓰지 않음. 표의 모든 숫자는 파일 경로로 추적 가능해야 함.
8. 성능을 위해 라벨·매칭 규칙·τ·표본을 바꾸지 않음. 라벨 규칙 변경은 버그 수정일 때만, 변경 전후 수를 기록.
9. 실패한 실험 결과도 보존·기록.
10. GPU 사용·권한 변경·sudo 금지. HF 토큰·비밀번호·서버 IP는 어떤 파일·로그·커밋에도 쓰지 않음. `~/ghj/.hf` 읽지 않음. `huggingface-cli login --force` 금지.
11. 비용이 크거나 되돌릴 수 없는 작업(§5 D-승인)은 하지 않고 `BLOCKERS_AND_DECISIONS.md`에 제안.
12. `statements_llm.pkl`, `miss_review.csv`, 팀원 CSV, 영상·프레임 PNG는 커밋 금지(`.gitignore` 확인). 데이터셋 문장은 해시로만.
13. 실행 중인 chain job(`run_chain.sh`)이 있으면 중단·수정 금지.

---

## 7. Progress Tracking (파일, 모두 `docs/`)
- `EXECUTION_PROGRESS.md` — 작업 ID별 상태(todo/running/done/blocked), 시작·종료 시각, **마지막 실행 명령**, 결과 경로, 다음 작업. 매 작업 전후 갱신. 세션이 끊겨도 이 파일만 보고 이어갈 수 있게.
- `EXPERIMENT_REGISTRY.md` — 실험 1건 = 1행: id, 표(candidates/oracle), 커밋 해시, 명령, 입력 파일+mtime, 출력 경로, 양성 수, scene 수, 핵심 수치(AUROC·CI), 표본 부족 여부, 비고.
- `CODE_FIX_LOG.md` — 이슈 ID별 수정(위에 초기 내용 있음). append-only.
- `MATTER_PILOT_RESULTS.md` — 65가 `work_v1b/pilot/<table>/`에 생성. 최신본을 `docs/MATTER_PILOT_RESULTS_<table>.md`로 복사(원본은 그대로).
- `BLOCKERS_AND_DECISIONS.md` — 막힌 것, 자율 판단한 것(근거 포함), 승인 필요 제안, 사람 주석 대기.

기록 형식: 날짜·시각(KST)·작업 ID·한 줄 사실. 추측은 "미확인"으로.

---

## 8. Final Deliverables (사용자가 돌아왔을 때 바로 보는 것)
`docs/PILOT_SUMMARY_<date>.md` 한 장에 아래를 링크와 함께:
1. 완료된 작업(T-ID 목록)과 수정된 코드(커밋 해시·CODE_FIX_LOG).
2. 테스트 결과(audit/전체 suite 수치).
3. 실제 실험 결과: 깔때기 6단계 표, oracle 표·candidates 표의 모델 비교(AUROC/AP + paired CI + scene 수 + fold별 양성 수), 4-way 세트, 셔플·절제, 선택적 예측 곡선, FP/video.
4. 학습·검증 loss 그래프(`figs/curves_*.png`), 체크포인트 경로, roundtrip 결과.
5. 실패 원인 분석: 후보 재현율 깔때기, 손 특징 진단, shortcut 검사(T10).
6. 시각화: 68 GT-miss 카드, 69b DINO 시계열, 67 증거 카드 경로.
7. **현재 RQ에 대한 판단**: "맥락이 visibility-only보다 낫다"는 paired CI 하한 > 0일 때만; 아니면 "근거 없음/표본 부족"으로. 과장 금지.
8. 아직 필요한 사람 주석(H1 gt_miss_review, H2 DINO 유효성, H3 블라인드 시트).
9. 사용자가 결정할 사항(D-승인 목록: raw 재추출, VideoMAE 재학습, DINO 전체 임베딩, test 평가 시점, push).
10. 논문·발표에 필요한 다음 작업(C1 맥락 검증 결과, C2 실패 해부학(깔때기+68 분류), C3 영상 단위 한계; `run_unseen.sh`; AI Usage Statement; 슬라이드).

---

## 9. Claude Code에 함께 전달할 파일 목록
필수(저장소 안, 커밋됨):
- `docs/MATTER_AUTONOMOUS_EXECUTION_HANDOFF.md` (이 문서)
- `docs/CODE_FIX_LOG.md`, `docs/MATTER_CODE_AUDIT_REPORT.md`, `scripts/audit_smoke_checks.py`, `tests/audit/test_audit_pilot.py`
- `docs/MATTER_PILOT_EXECUTION_PLAN.md`, `docs/MATTER_FINAL_RESEARCH_AND_PAPER_PLAN_v3.md`, `..._v3_1_addendum.md`(설계 근거; 충돌 시 **이 인수인계 문서 > v3.1 > 실행계획 > v3**)
- `docs/PLAN_1212.md`(진단 수치), `docs/RUN_GPU.md`(서버 절차), `docs/RUNBOOK.md`, `docs/PREREGISTRATION_1207.md`(동결 규칙)
- `configs/default.yaml`, `configs/rave_synonyms.yaml`
- 코드: `matter/context.py`, `matter/pilot.py`, `scripts/_common.py`, `scripts/60–69`, `scripts/45_m0_sliding.py`, `matter/pipeline.py`(raw 스키마), `matter/perception/{sam3_tracker,linking}.py`
서버에만(커밋 금지, 읽기만): `work_v1b/raw/`, `work_v1b/videos.pkl`, `work_v1b/statements_llm.pkl`, `work_v1b/pilot_bak_*/`, 영상 폴더.
사용자 보관(전달 시 첨부): 60편 smoke zip(`pilot_smoke.zip`: audit_dev.md, MATTER_PILOT_RESULTS.md, timing_dev.json, results/) — 수정 전 코드 결과이므로 참고용.
