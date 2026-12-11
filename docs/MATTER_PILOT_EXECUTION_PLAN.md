# MATTER Pilot — Execution Plan (12/12 03:00)

목적: **명시적 물리 맥락 벡터 C가 정상적인 물체 부재와 실제 존재 위반의 판별을 개선하는가**를 기존 cache(SAM 3.1·MoGe-3·recheck·link)만으로, CPU에서, 사람 주석 전에 확인한다. 결과는 `MATTER_PILOT_RESULTS.md`(65가 생성, 숫자만)에, 해석과 결정은 그 파일 아래에 사람이 적는다. test 미열람(62가 거부).

## 0. 연구 질문 (하나)
**RQ.** Can an explicit physical-context vector $C=[C_S;C_T;C_R;C_I]$ improve the verification of object-permanence violations in generated video — i.e., given an object and a candidate time, separate explained absence (occlusion, frame exit, carrying, tracker miss) from a true violation?

- **핵심 연구 = Oracle-conditioned verification**: 후보(물체·시점)가 주어진 상태에서 판별. 라벨: 전문가 문장과 (명사+시점+종류) 매칭된 후보 = violation; CN 후보 = normal(원인은 휴리스틱 층, 사람 시트로 교차검증); P/HN의 전문가 시점 ±1 s 밖 후보 = normal(P) 별도 보고; ±1 s 안인데 매칭 안 됨 = unknown(학습 제외, 수만 보고). 62·64가 이 라벨을 만든다. **"Oracle"은 물체·시점을 전문가가 준 것만 뜻하고, 특징·판정에는 전문가 문장이 들어가지 않는다.**
- **확장 연구 = Automatic detection**: 같은 모델을 자동 후보 전부에 적용한 사건 단위 지표(64의 Eval B). 파일럿에서는 보고만.

## 1. 출력 구조 (v3.1)
- **Violation score** $s\in\mathbb{R}$ (학습 헤드 출력, 연속). 클래스 아님.
- **Evidence reliability** $r\in[0,1]$ (학습 없음): 관측된 맥락 출처 비율(깊이·재분할·손·가림체) + 인스턴스 유일성 + 추적 지속. `pilot.evidence_reliability`.
- **Abstention** = 선택적 예측: $r$ 하위 q%를 보류하고 coverage·selective risk·violation recall·원인별 FP를 q∈{0,10,20,30}%에서 보고. Unknown 클래스 없음. 결측 하나로 자동 보류하지 않음(결측은 비트로 입력되어 모델이 다른 맥락으로 판단).
- **Evidence record** (`pilot.evidence_record`): occlusion / frame_exit / relocation / interaction / tracking / post-window / reliability — 설명이지 판정이 아님. 원인별 지도학습 없음.
- 개념 구분(보고 문장): 정상 물리 현상(설명됨) / perception failure(추적·분할 오류: 재분할·같은 명사·재연결 증거) / 실제 위반(설명 없음 + 미복귀) / 판단 불가(증거 신뢰도 낮음 → abstain). 모델은 앞 둘 vs 셋째를 가르고, 넷째는 $r$로 처리.

## 2. 모델 (같은 후보·같은 장면 분할·같은 창 ±1 s)
| ID | 모델 | 입력 | 학습 | 64 이름 |
|---|---|---|---|---|
| M0 | 규칙 검증기(v1b 재현) | 임계 규칙 | 없음 | `rule_v1b` |
| M1 | 가시성 이력만 | run/speed/area/동명 수 | CN 밀도 | `history_only` |
| M2 | VideoMAE 창 로짓(사건 주변 1 s) | 45 `--all` 출력 | 지도 로지스틱 | `videomae_window` (45 없으면 상수) |
| **M3** | 물리 맥락 벡터 C | 35 특징 + 결측 비트 | **지도 로지스틱 / 작은 MLP** | `supervised`, `mlp` |
| M4 | VideoMAE 창 로짓 + C | | 지도 로지스틱 | `supervised_plus_vm` |
| 비교 | 정상 밀도 모델 | C | CN만 | `diag_gauss`, `shrink_gauss`, `gmm` |
| 비교 | v2 조건부 가시성 | 1스텝 특징 | CN 스텝 | `v2_cvp` |
| 통제 | 결측만 / 유형+길이만 | 비트 / kind+길이 | 지도 | `missing_only`, `type_len_only` |
절제(64 자동): 군 제거·단독(spatial/temporal/relational/identity), **출처 제거(sam/moge/recheck/link)**, 통제 셔플(kind×생성기 층 안에서 군별 열 치환), 하드 게이트 추가. 창 길이 변화(±0.5/±2 s)는 62 `--wb/--wa` 옵션 추가 후(P1).

## 3. 라벨: 확보 / 필요
| 라벨 | 상태 | 출처 |
|---|---|---|
| 영상 P/HN/CN | 확보 | videos.pkl |
| 전문가 시점·명사·패턴 | 확보 | statements_llm.pkl (LLM 추출; 정확도 0.719) |
| 후보 violation/normal/unknown | 62가 생성 | 매칭 규칙 §0 |
| 정상 원인(가림/화면 밖/들림/추적 오류/용기) | 휴리스틱(순환적) | `cause_label` |
| **사람 원인 라벨** | **필요(파일럿 시트 100)** | 63 → 혜진·자연 |
| perception failure 라벨 | 없음 → 사람 시트의 segmentation_failure/id_switch로 일부 | 63 |
| 심각도 | 확보, 미사용 | — |
새 학습 라벨은 필요 없다. 사람 시트는 평가·휴리스틱 검증용.

## 4. 실행 순서 (서버, `cd ~/ghj/matter`, conda matter, `$S` 설정 후)
```
git pull
python -m pytest -q tests/test_context.py tests/test_pilot.py        # 코드 검증 (합성 데이터)
python scripts/61_pilot_audit.py $S --raw raw --split dev            # 1-2. cache 감사 + 깔때기  (CPU, ~분)
python scripts/62_pilot_context.py $S --raw raw --split dev          # 3. 후보 + C             (CPU, 영상당 ~1 s 추정 → 2,541개 ≈ 40분 추정, 미확인)
python scripts/63_pilot_sheet.py $S --split dev --n 100 --prefer-val # 4. 사람 시트
python scripts/64_pilot_models.py $S --split dev --folds 5 --boot 300 # 5-6. 모델·절제·부트스트랩·roundtrip (CPU, 수십 분 추정)
python scripts/65_pilot_report.py $S --split dev                     # 7. 결과 MD
```
선택(GPU 1개, M2/M4용): `python scripts/45_m0_sliding.py $S --split dev --all` → `results/m0_sw_dev.csv`가 있으면 64가 자동으로 M2/M4를 채움. (시간: 창 수 × 전방향; 미확인.)
`--limit 60`으로 먼저 짧게 돌려 경로·시간을 확인한 뒤 전체.

입출력: `work_v1b/raw/*.pkl.gz`(입력; `paths.work`가 `./work_v1b`면 `$S` 뒤에 `paths.work=./work_v1b` 추가) → `work_v1b/pilot/{audit_dev.md, candidates_dev.pkl, steps_dev.npz, sheet_dev.csv, results/*, training_logs/*, MATTER_PILOT_RESULTS.md}`.

## 5. 파일럿 평가 지표 (64·65)
- A 후보 단위: AUROC·AP (violation vs CN-normal), AUROC vs normal(P), τ(0.1 FP/video, fold-train CN)에서 violation recall·원인별 FP율, unknown 수, **선택적**: coverage·AUROC·recall·FP·risk at abstain 0/10/20/30%.
- B 사건 단위: object coverage, candidate recall, joint AP, R@τ, temporal hit(t_c, t_v), conditional, CN/HN FP/video.
- C 학습: 로지스틱 반복별 목적함수·grad norm·수렴; MLP epoch별 train/val BCE·AUROC·best epoch; 밀도 모델 전이별 NLL·표본 수; Brier/ECE. `pilot/training_logs/<model>/fold_k/seed_s/{config,metrics.csv,summary.json,best_checkpoint.joblib}`; roundtrip.json.
- D 통계: 장면 부트스트랩 CI(OOF), 표본 수, 생성기별 차이(features.csv·models.csv에서 집계; 65 §).
- 해석: 로지스틱 계수(표준화 특징 기준)·군 제거·출처 제거·셔플. attribution을 인과로 쓰지 않는다.

## 6. Go/No-Go (결과 전 고정; 65가 판정 출력; 통과 ≠ 성공 주장)
- G-A C 유효: `supervised` AUROC > `type_len_only`·`missing_only` + 0.05 (부트스트랩 CI 하한 참조).
- G-B 밀도 적절: `shrink_gauss` ≥ `supervised` − 0.05 (아니면 시나리오 B: 맥락은 유효, 정상 밀도는 부적절 → 지도/MLP 채택).
- G-C 후보 재현율 ≥ 0.5 (아니면 C: 제안·추적 먼저).
- G-D 정상 가림 FP: `shrink_gauss`/`supervised`가 `rule_v1b`보다 낮고 violation recall 유지 (아니면 D).
- G-E 추적 오류 분리: AUROC vs tracker_miss ≥ AUROC vs occlusion_return − 0.1 (아니면 E: 정체성 보강).
- G-F 지름길: `missing_only` < `supervised` − 0.1, 생성기별 AUROC 범위 < 0.15 (아니면 F).
- 시나리오 A(전부 통과) → v3 확장. 각 시나리오의 대응은 v3 pilot 요청 §8 그대로.

## 7. 논문 기여(파일럿 통과 시)와 필요한 표·그림
- **C1** Explicit physical-context verification: 맥락 벡터 + 학습 헤드가 규칙·이력·일반 영상 특징보다 정상 부재/위반을 잘 가른다(M0–M4 표, 군·출처 절제, 셔플). → **Tab 3**(M0–M4 oracle-conditioned), **Tab 4**(절제), **Fig 4**(원인별 FP vs recall, 선택적 곡선).
- **C2** 실패 해부(이미 수치) → Fig 3.
- **C3** 영상 단위 한계(이미 수치) → Tab 5.
- 확장: 자동 탐지 사건 단위(Tab 6, 부록 가능), 사람 시트 일치도(Tab 7).
- Fig 1: 한 후보의 evidence record + score + reliability; Fig 2: C의 4군 → 헤드 → (score, r, record).

## 8. 재현성(유지)
train/val loss·AUROC/AP 기록, 모든 헤드 저장(feature order·정규화 통계·설정 포함), 별도 프로세스 roundtrip, 장면 분할, test 동결·1회. 파일럿 모델은 train+val 전체 재학습 전 fold 모델로만 쓰고, test용 최종 모델은 동결 후.

## 9. 알려진 한계 (지금)
- RAFT 흐름·DINO 임베딩은 현재 C에 없음(박스 운동·SAM 동명 트랙으로 대체). 출처 절제 표에 "raft/dino: 미포함"으로 명시. P1에서 추가 후 재비교.
- 정상 원인 라벨은 특징과 순환적 → 사람 시트가 보정.
- 전문가 주석 비완전 → P 영상의 미매칭 후보는 "unverified"로 표에서 분리.

---

## 10. 12/12 03:20 추가 — 파일럿 전 확인 사항 반영
- **평가 이름**: (a) *Candidate-conditioned verification* — 자동 후보를 전문가 명사·시점과 매칭(= 현재 Eval A; 후보 생성에 의존하므로 "추적과 독립"이라 쓰지 않음); (b) *True-oracle verification* — 사람이 물체·시점을 준 시트(63 → 66), 소규모; (c) *Automatic detection* — 사건 단위. 65가 이 구분을 결과 MD 머리에 적는다.
- **약한 라벨 명시**: 전문가 문장(LLM 추출)·휴리스틱 원인·"P/HN의 ±1 s 밖 = normal"은 모두 weak label. 사람 시트 100건(66)이 독립 평가.
- **RAFT 추가(완료)**: raw의 `flows`에서 4개 특징(`flow_mag_pre`, `flow_out_pre`, `cam_flow`, `rel_flow_occ`) + `flow_missing`. 출처 절제에 `raft` 포함 → "RAFT 있음/없음" 단계적 비교가 자동으로 나온다. DINO는 여전히 없음(대표 사례 재추출은 P1).
- **M2/M4**: `results/m0_sw_dev.csv`(45 `--all`) 없으면 **미실행(N/A)**로 표시, 상수로 돌리지 않음. 최종 단계에서 창 로짓 대신 창 임베딩(768-d) 비교·결합은 P1.
- **Smoke test**: `62 --limit 60`은 subset×생성기×장면을 섞어 뽑음. 62·64가 실행 시간·peak RSS를 `timing*.json`에 기록. 상수에 가까운 특징은 `features.csv`의 mean/missing으로 확인.
- **신뢰도 r**: 학습 없음·검증 안 된 값. `rel_auroc_correct`(r가 τ에서의 정오를 예측하는 AUROC)로 타당성 확인; 보류 0%가 기본 결과, 선택적 지표는 부가.
- **Go/No-Go**는 탐색적 기준. 밀도 모델·자동 재현율 실패 ≠ 맥락 검증 실패(§6 시나리오 B·C).

## 11. Physical Evidence Visualization and Explainability (요구사항 반영, 파일럿 범위)
원칙: 지각 증거(SAM 마스크·MoGe 깊이·RAFT 흐름·DINO 유사도)와 판단 증거(헤드의 특징 기여)를 **분리**해서 보여주고, 둘 다 인과 설명으로 쓰지 않는다. 시각화는 단일 RQ(맥락 벡터의 유효성)를 뒷받침할 뿐 새 질문이 아니다.

| 자료 | 비용 | 구현 | 근거가 되는 실험 |
|---|---|---|---|
| 사건 전·중·후 프레임 + SAM 마스크(대상 빨강/손 파랑/기타 회색/마지막 위치 노랑) | cache + 영상 읽기 | **67** | — |
| MoGe 상대 깊이(유효 영역만, 비계량 명시) | cache | 67 | occ3d 특징 |
| RAFT 흐름 색지도 | cache | 67 | flow 특징 |
| DINO 유사도 지도 | **GPU, 대표 사례만** | P1 | identity |
| 맥락 벡터 히트맵(표준화, 군 색) | cache+헤드 | 67 | — |
| 로지스틱 coef×z 기여(사건별) | 헤드 필요 | 67 | 계수 안정성(시드/폴드) |
| MLP 기여 | 헤드 필요 | P1(Integrated Gradients, SHAP) | 치환 중요도 |
| Gaussian: 정상 분포와의 Mahalanobis·축별 편차 | 헤드 필요 | P1 | — |
| evidence record + r JSON | cache | 67 | — |
| MP4(±1 s 오버레이) | cache+영상 | 67 `--gif` | — |
| 맥락 공간 PCA/UMAP, 원인별 분포, 상관 행렬 | cache | P1(`68`) — 탐색적, 판별 입증 아님 | E-X3 |
| 대표 사례 선정 | OOF 점수 규칙(상위 위반/놓친 위반/CN 오탐; 손으로 고르지 않음) | 67 `--top k` | — |
| 정량 연결 | 군 절제·출처 절제·셔플·치환 중요도·시드 간 계수 안정성 | 64 | — |
논문 배치: Fig 1(정상 부재 vs 위반, 67 카드 2장), Fig 2(방법), Fig 5(사건 증거+기여, 67), Fig 6(절제, 64) 본문; Fig 3·4·7과 MP4는 부록·발표·GitHub.
VideoMAE attribution(토큰 기여)은 헤드 출력에 연결된 방법(gradient×input on tokens)으로 P1; attention map을 설명으로 쓰지 않음.

## 12. RAFT·DINOv2 단계적 확장 (12/12 03:15; 초기 파일럿을 지연시키지 않음)
- **현재 벡터 = base35 + RAFT 5**(이미 포함: `flow_mag_pre`, `flow_out_pre`, `cam_flow`, `rel_flow_occ`, `flow_missing`; raw `flows` 사용). DINO는 없음.
- **4-way 비교**(64 자동, 같은 후보·폴드·헤드): `set_base35`, `set_base+raft`, `set_base+dino`, `set_base+raft+dino` — supervised/mlp/shrink_gauss 각각. DINO 세트는 69 출력이 있을 때만 실행, 없으면 NOT RUN.
- **69_dino_context.py (GPU, 서버)**: 후보당 ~12 크롭으로 `dino_sim_post_mean/max`(마지막 위치에 아직 같은 외관이 있는가), `dino_sim_reloc`(가까운 시각에 시작한 동명 트랙이 같은 물체인가), `dino_sim_same_noun`(살아 있는 동명 트랙과의 유사도 = 인스턴스 구분), `dino_drift_pre`(사건 전 외관 변화), `dino_missing`. `--fake`로 CPU 검증 완료. 실행: `HF_HUB_OFFLINE=1 python scripts/69_dino_context.py $S paths.work=./work_v1b --split dev` → 이후 64 재실행.
- RAFT 확장(P1): 흐름 기반 예상 이동 위치·손-물체 co-motion(현재는 SAM 박스 운동). 코드·캐시 삭제 없음.
- 시각화: 67이 69 출력이 있으면 DINO 특징을 카드에 표시; 패치 유사도 지도는 69 `--simmaps`(P1).
