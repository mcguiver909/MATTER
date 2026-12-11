# MATTER — Final Research and Paper Plan (Single Source of Truth)

작성 12/12 02:00 (강혜진·Claude). `PLAN_1212.md`는 원본 보존. 이 문서는 그 계획을 CVPR 리뷰어 관점에서 다시 검토한 뒤 **확정한** 연구 설계와 논문 설계다.
근거: 코드(`matter/`, `scripts/`), 진단 47·48·50·52·53·55, 사전등록 §1–22, 논문 초안 v14, 12/11–12 선행연구 조사(아래 References의 [V] 표시는 이번 세션에서 원문/페이지를 직접 확인한 것, [B]는 서지만 확인·초록 재확인 필요).
test 라벨·결과는 보지 않았고 기존 결과 파일은 바꾸지 않는다.

표기: 한국어 = 검토·구현 지침, 영어 = 논문에 그대로 쓸 문장·수식·캡션. `[TBD: …]` = 아직 없는 숫자.

---

## 1. Executive Summary

**한 줄**: 생성 영상의 물체 영속성 위반을 **영상 단위 점수**로는 사람·MLLM·자기지도 모델 모두 못 잡는다는 것이 이 데이터셋(Physion-Eval)과 선행 벤치마크의 공통 결과다. 우리는 문제를 바꾼다 — 영상에 점수를 매기지 않고, **물체마다 "정상 역학(가림·화면 밖·카메라)이 설명하지 못하는 가시성 변화"를 놀람(surprise)으로 재고, 그 물체와 시점을 낸다.** 그리고 Physion-Eval의 0.1초 시점 주석으로 이를 **사건 단위**로 처음 평가한다.

**핵심 결정 (PLAN_1212 대비)**
1. 수식 교체: 차분 방정식 ΔQ = f + r (가려지면 Q 미관측 → 성립 안 함) → **관측 가능성을 포함한 정상 역학 우도** p(v_{t+1}, q_{t+1} | 과거, 설명 변수), 놀람 = −log p. PLATO/ADEPT/V-JEPA와 같은 정의이고 "가림 뒤 미복귀"가 자연히 잡힌다.
2. 범위 축소: 이번 논문의 **입증 범위는 존재(V1/V2) 성분**. 크기·개수·내용물은 정의만(Problem Formulation) 두고 구현·주장하지 않는다. 평가 보고는 P 전체 층별로 하되 주장은 존재 층에서만.
3. 모듈 제거: 벡터 수준 합성 양성, b1/b2 이중 구조(→ 모델 계열 선택 하나), 재추적을 주 결과의 전제로 두는 것.
4. 어휘 확장 A는 **빈도 기준선(전역 상위 3 명사)과 먼저 비교**; 조건부가 확실히 나을 때만 채택. 재추적 자체는 P2.
5. MVE(최소 검증 실험): 기존 raw + 도구 트랙 판정 포함 + 손 주변 영역, DINO 없이, 존재 성분만, 정상 역학 = 로지스틱. **CPU 하루.** 핵심 가설(설명 조건부 놀람이 물체·시점을 짚는가)을 가장 싸게 검증.
6. 주 지표: 사건 단위(시점 적중률·tIoU·물체 일치·정상 영상 오탐률). 영상 단위 AUROC는 맥락.

**리뷰어 한 줄 요약**: "Object-level, explanation-conditioned surprise for conservation violations in generated video, with the first event-level evaluation on Physion-Eval timestamps, and an anatomy of where generators fail."

---

## 2. 기존 연구계획(PLAN_1212)에 대한 비판적 평가

| 설계 결정 | 판단 | 이유 |
|---|---|---|
| 연구 질문: "어느 물체가 언제 얼마나" | **유지** | RCA(48)·52·55가 보여준 실패가 전부 물체·시점 수준. 영상 단위는 모든 선행연구가 막힘(Physion-Eval MLLM J 9.8%, GeoPhys 단일 백본 AUROC 57–61, V-JEPA2 프로브 0.58 [V]). |
| 상태 시계열(물체 중심) | **유지** | 현재 파이프라인의 보류(P 57%)가 2D 겹침 하나로 결정됨. 설명 변수를 벡터로 모아야 학습이 가능. |
| ΔQ = f(z) + r | **수정** | Q는 가려지면 **관측되지 않는다**. 차분이 정의되지 않는 프레임이 바로 위반이 일어나는 프레임. 관측 모델이 필요(§6). |
| CN만으로 정상 역학 학습 | **유지** | 양성 라벨 잡음(0.719)을 피함. Liu 2018·Garrido 2025 계열 [B/V]. 단 CN도 생성 영상이므로 "정상"이 실사와 다름을 명시. |
| 미분 가능 규칙 b1 + conv b2 | **수정(통합)** | 둘 다 p_θ의 모델 계열이다. "로지스틱(해석) vs GRU(용량)"으로 같은 틀 안의 ablation. |
| 전문가 물체·시점을 학습 라벨로 | **수정(축소)** | 주 모델은 CN만으로 학습(비지도). 전문가 라벨은 (i) 2단계 보정기(로지스틱, 소수 파라미터)와 (ii) 어휘 확장에만. 이유: 양성 라벨 잡음 + 과적합 전력(47) + "라벨 없이도 된다"가 더 강한 주장. |
| 어휘 확장 A (캡션+첫 프레임 → 명사) | **대안 검토** | 빈도 기준선과 비교 전엔 필요성 미입증. 재추적 GPU 비용(추정 4–6 h, 미확인). → P1, 기준선 먼저. |
| 손 주변 영역 | **유지(P1)** | C2 (ii) 손에 쥔 물체 3배 농축의 직접 활용. 명사 없음 → 시점 채점만. |
| 도구 트랙 판정 포함 | **유지(P0)** | 00068·00069에서 위반 물체가 회색 트랙. 코드 한 줄. |
| 중복 트랙 병합 | **유지(P0)** | 같은 물체 2–3 트랙(00067, 00150) → 가짜 V2. 기존 `merge_duplicate_containers` 일반화. |
| 크기·개수·내용물 성분 | **제거(이번 구현)** | 4일 안에 검증 불가. 수위 측정은 이미 실패 기록. 정의만 남김. |
| 벡터 수준 합성 양성 | **제거** | "존재 채널을 0으로" 만든 가짜는 설명 변수가 없는 계단 변화 → 실제(가림 뒤 녹아 없어짐)와 다름. 학습 보조 가치 < 도메인 간극 위험. |
| MIL 순위 손실 | **제거** | 주 모델이 비지도이므로 불필요. 보정기는 매칭된 트랙만. |
| 앙상블 불확실성 | **P2** | 5 시드는 싸지만 "유효한 불확실성"의 검증(보정 곡선)까지는 시간 없음. |
| P 전체 범위 | **수정** | 보고는 전체·층별, **주장은 존재 층**. "다 다룬다"는 말 금지. |
| G0–G3 절대 임계 | **수정** | 근거 없는 숫자 → 상대 기준(우연·CN 대비)으로 §8.4. |
| 일정(토요일에 A·재추적·56·f·게이트) | **수정** | 불가능. MVE 우선, 재추적은 분리(§15). |
| 사건 단위 주 지표 | **유지** | 선행연구에 수치 평가 없음(§4). 정상 영상 오탐률 필수. |
| J·VLM 비교 | **유지(맥락)** | 각주 인용. Qwen 재현은 P2. |

**더 단순한 대안 검토**: (a) "도구 포함 + 가림 복귀 확인" 규칙 두 줄만 고쳐 v1b를 재평가 — 가장 싸고, MVE의 **기준선**으로 넣는다(규칙 수정 vs 학습된 정상 역학). (b) 전역 VAD(전체 프레임 DINO 미래 예측 잔차) — 물체 구조가 필요한지의 **대조군**. 둘 다 §8에 포함.

---

## 3. 설계 변경 내역과 근거 (요약)

| # | 변경 | 근거(파일) |
|---|---|---|
| 1 | 판정 규칙 → CN 학습 정상 역학 우도 | 48 RCA: 보류 "occluded" P 57%·CN 51%, 규칙 AUROC 0.54; 50 probe: 2D 보류가 마스크 끊김과 구분 안 됨 |
| 2 | 도구 트랙 판정 포함 | 53 타임라인 00068·00069: 위반 물체(knife/fork)가 TOOL_PROMPTS로 제외; 55: in_hand P 13.9% vs HN 4.5% |
| 3 | 중복 병합 | 53: bowl#m0/m3/m5 같은 그릇; 48: P 후보 7.3/영상 |
| 4 | 손 주변 영역 | 55: (V1∨V2)∧hand_scene P 영상 18.7%(=존재 P의 31.6%) |
| 5 | 범위 보고 P 전체·주장 존재 층 | 55: P의 59.2%만 V1/V2; P_out 579 제외 문제 |
| 6 | 주 결과 = 사건 단위 | 사전등록 §19 E5; 선행연구 조사(§4) |
| 7 | 라벨 사용: 보정기·어휘에만 | 47: 헤드 train 0.94/val 0.65; 라벨 정확도 0.719 |
| 8 | 수식 교체 | §6 |

---

## 4. Research Gap and Novelty

### 4.1 비교표 (원문 확인한 범위에서)

| 연구 | 문제 | 입력→출력 | 물체 중심 | 명시적 관측량 | 정상 역학 학습 | 교란(설명) 변수 | 탐지 방식 | 물체·시점 위치 | 학습 라벨 | 불확실성 | 평가 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **PLATO** (Piloto 2022) [B] | 합성 VoE | 분할된 물체 슬롯→놀람 | ○ | ○(슬롯) | ○(자기지도) | × | 예측 오차 | 시간(놀람 곡선), 물체 슬롯 | 없음 | × | 쌍 비교 |
| **ADEPT** (Smith 2019) [B] | 합성 VoE | 물체 상태 입자필터→놀람 | ○ | ○(위치·크기) | ○(물리엔진) | ×(가림은 렌더러가 처리) | 입자 가중치 | 시간 | 없음 | ○(입자) | 쌍 비교 |
| **V-JEPA** (Garrido 2025) [V] | 합성 VoE | 영상→표현 예측 오차 | × | × | ○(자기지도) | × | 놀람 max | 시간만(국소화 논문: 위반 자리와 불일치 [V]) | 없음 | × | 쌍 비교, IntPhys 98 / InfLevel 62 |
| **GeoPhys** (Internò 2026) [V] | 합성·생성 VoE | 프레임 임베딩 궤적 기하 | × | × | ×(학습 없음) | × | 곡률·속도변동 z | × (평가 안 함) | 없음 | × | 쌍 비교, AUROC 57–61 단일 |
| **PhysicsLENS** (2025) [V] | 생성 영상 물리 | 측정 신호+VLM | △(그라운딩) | ○(깊이·추적) | × | × | VLM 판정 | × | — | × | AUC 0.58→0.72 |
| **PhyProbe** (NVIDIA) [V] | 생성 영상 물리 | 영상→스칼라 | × | × | × | × | 학습된 점수 | × | 사람 선호 | × | 쌍 비교 82.4, ρ 0.458 |
| **VideoPhy-2 / VideoCon-Physics** [B] | 생성 영상 물리 | 영상+텍스트→점수 | × | × | × | × | VLM | × | 사람 평점 | × | ρ |
| **PVBench rules** [B, 코드 확인 12/8] | 생성 영상 | 박스·개수→규칙 | ○ | ○(2D) | × | ×(가림 없음) | 규칙 | △ | 없음 | × | — |
| **Physion-Eval** (Zhang 2026) [V] | 벤치마크 | MLLM 비평가 | × | × | × | × | 프롬프트 | 정성적 | — | × | J 9.8%(1인칭) |
| **MATTER (이 논문)** | 생성 영상 보존 위반 | 영상+캡션→사건(물체, 시점, 종류, 크기, 설명 변수) | ○ | ○(가시성, 투영 크기, 깊이) | ○(CN만) | **○(가림·화면 밖·카메라·손, 3D)** | 설명 조건부 놀람 | **○ 물체+시점** | CN만(+보정기) | (P2) | **사건 단위 + 영상 단위** |

### 4.2 해결된 것 / 안 된 것
- 해결됨: 합성 벤치마크에서 영상 수준 VoE(V-JEPA 98%); 생성 영상의 영상 단위 점수가 사람 평점과 중간 상관(PhyProbe ρ 0.46).
- 미해결: (i) 생성 영상에서 **어느 물체가 언제** — 어떤 방법도 수치 평가 없음(VidForensics·VICA는 인페인팅 구간/영역, 물리 아님 [V]). (ii) 놀람이 **위반 자리에서 나는지** — 국소화 논문이 부정 [V]. (iii) 가림·화면 밖 같은 **정상 설명**과 위반의 분리 — PLATO/ADEPT는 합성 렌더러가 가림을 알려주고, 생성 영상엔 그런 게 없음. (iv) 생성 모델이 **무엇을** 못 지키는지(프롬프트 밖 소품, 손)의 정량 — 없음.

### 4.3 우리의 novelty (모델 결합이 아닌 것)
1. **Explanation-conditioned surprise at the object level**: 정상 역학 p(visible, size | history, explanations)를 CN에서 배우고, 설명 변수(3D 가림·화면 밖·카메라·손)를 조건으로 넣어 "설명 가능한 사라짐"을 뺀 놀람을 낸다. 선행 VoE는 설명 변수가 없거나(V-JEPA, GeoPhys) 렌더러가 준다(PLATO/ADEPT).
2. **Event-level protocol on Physion-Eval**: 0.1초 시점 주석으로 물체·시점 일치, tIoU, 정상 영상 오탐률을 정의하고 기준선(우연·M0-sw·추적 끝·전역 VAD)과 비교. 첫 수치 평가.
3. **Anatomy of failures**: 프롬프트 밖 소품 63%, 손 3배 농축, 2D 가림 보류 57%, 변형 5%(라벨 밖). 생성 모델·라벨 체계 양쪽의 사각지대.

### 4.4 C1·C2·C3 연결
C2(어디서 실패하나)가 C1의 설계(무엇을 추적하고 무엇을 설명 변수로 두나)를 **결정**하고, C3(영상 단위는 왜 안 되나)가 C1의 평가 수준(사건 단위)을 **정당화**한다. 억지 결합이 아니라 "진단 → 설계 → 평가 수준"의 인과. 논문 순서도 이 순서(§11).

### 4.5 Research Question and Hypotheses
**RQ**: In generated videos, can violations of object permanence be localized to the object and the moment by scoring, per object, changes of observed presence that normal dynamics — occlusion, frame exit, camera motion — cannot explain?

- **H1 (coverage)**: 도구 트랙 판정 포함 + 손 주변 영역으로 전문가 위반 물체가 후보에 드는 비율이 37%(52)에서 유의하게 오른다. 측정: 커버율 전/후, 장면 bootstrap CI.
- **H2 (localization)**: 설명 조건부 놀람의 argmax 시점이 전문가 시점 ±0.5초에 드는 비율이 우연(7.4%)·M0-sw·추적 끝·전역 VAD보다 높고, 차이의 CI 하한 > 0. 정상 영상 사건 오탐률은 기준선 이하.
- **H3 (explanations matter)**: 설명 변수 z를 빼면(z=∅) 또는 2D 겹침만 남기면 H2 지표가 떨어진다(절제).
- **H4 (video-level is shortcut-dominated)**: 캡션만 TF-IDF ≥ VideoMAE; within-scene AUROC는 0.5 근처; 생성기-ID로도 AUROC > 0.5. (이미 val에서 0.739 / 0.52 / [TBD]).
- **H5 (what generators break)**: 전문가 위반 물체는 캡션 밖·손 안에 농축 (이미 수치 있음, test에서 재확인).

H1·H2·H3가 C1, H5가 C2, H4가 C3.

---

## 5. (H 요약은 §4.5) — 이 절은 번호 유지를 위해 비움

---

## 6. Mathematical Formulation

### 6.1 정의 (논문용)
Let a video have frames $t=1..T$ sampled at the geometry rate (8 fps; $\Delta t = 0.125$ s). For each tracked object $k$ we observe
- visibility $v_{k,t}\in\{0,1\}$ (a mask with area above $a_{\min}$ exists),
- projected size $a_{k,t}\in(0,1]$ (mask area fraction) and median depth $d_{k,t}$ from MoGe-3, defining the **apparent size** $q_{k,t}=a_{k,t}\,d_{k,t}^{2}$ when $v_{k,t}=1$ (undefined otherwise),
- **explanation variables** $z_{k,t}$ computed at the object's last known location propagated by RAFT flow: occlusion by a mask that is in front (depth margin) and arriving (flow), hand overlap, distance to the frame border and outward flow, region flow magnitude, global depth-scale change (camera), presence of a liquid stream, and an observability indicator $o_{k,t}$ (depth valid, re-segmentation ran).

**Conservation (object permanence) as an assumption on normal dynamics.** In a physically consistent video an object does not cease to exist: a change of $v$ or a large change of $q$ must be accounted for by $z$ (it went behind something, out of frame, or the camera moved). We model normal dynamics as a conditional distribution learned from clean generated videos (CN):
$$p_\theta\big(v_{k,t+1},\,q_{k,t+1}\;\big|\;h_{k,t},\,z_{k,t}\big),\qquad h_{k,t}=\phi(v_{k,\le t},q_{k,\le t})$$
where $h$ summarizes the past (last observed $q$, time since last visible, visibility run length, mean $q$). The **surprise** of the observed next state is
$$s_{k,t}= -\log p_\theta(v_{k,t+1}\mid h_{k,t},z_{k,t})\;-\;v_{k,t}v_{k,t+1}\,\log p_\theta(q_{k,t+1}\mid h_{k,t},z_{k,t}).$$
The first term is a Bernoulli NLL (unexplained vanish or appear); the second a Gaussian NLL on $\log q$ (unexplained size change), active only when the object is visible on both sides. Surprise is normalized by the CN distribution of $s$ at the same visibility transition type ($z$-score), and aggregated over a window $W=0.5$ s: $S_{k,t}=\sum_{j\in W(t)} s_{k,j}$.

**Events.** An existence event is a local maximum of $S_{k,\cdot}$ above $\tau$ (set on validation CN at a fixed false-alarm rate), with non-maximum suppression of 0.5 s per object; its kind is vanish ($v:1\!\to\!0$) or appear ($0\!\to\!1$); its **magnitude** is $m = q_{k,t^-}\cdot \Delta_{\text{gone}}$ (apparent size before the event times the time it stays gone, in s), and its explanation record is $z_{k,t}$.

### 6.2 구분해야 할 여섯 가지 (리뷰어 질문에 대한 답)
| 현상 | 모델에서 어떻게 나타나나 | 구분 장치 |
|---|---|---|
| 실제 보존 위반 | $v$ 1→0 (또는 0→1) 인데 $z$가 가림·화면 밖을 가리키지 않음 → Bernoulli 놀람 큼; 이후 복귀 없음 | 정의 그대로 |
| 관측량의 정상 변화(회전·접근) | $q$ 변화가 흐름·카메라 스케일로 설명됨 → CN에서 학습됨 | $z$의 흐름·스케일 채널 |
| 정상 역학 예측 오차(모델 한계) | CN에서도 큰 $s$ | CN z-score 정규화; 정상 영상 오탐률 보고 |
| 분할·추적 오류 | $v$가 0이 되지만 재분할·같은 자리 패치가 물체를 찾음 | $z$의 재분할 점수, (P1) DINO 패치 유사도; 중복 병합 |
| 관측 불가능 상태 | 가려진 동안 $q$ 미정의, $v=0$이 설명됨 → 놀람 작음; **가림이 풀린 뒤** $v$가 1로 안 돌아오면 그때 놀람 | 관측 모델이 $v$를 직접 모델링; 지연 보고(§9) |
| 정상적 분포 이동(P 영상의 다른 글리치) | 보존과 무관한 $s$ 상승 | HN 대조(E2), 설명 변수 절제 |

**"f가 위반을 설명해 버릴 위험"**: $p_\theta$는 CN으로만 학습되고 입력은 과거 $h$와 **현재** $z$뿐이다(미래 상태·전문가 라벨 없음). $z$에 "마스크 있음/없음" 자체는 넣지 않는다(목표 누설). 위반이 가림과 **동시에** 일어나면 그 프레임의 놀람은 작고, 가림이 풀린 프레임에서 놀람이 난다 → 시점이 **지연**된다. 이것은 한계이자 정직한 출력이며, 평가에서 "가림 해제 시각 기준 적중"도 함께 낸다.

### 6.3 Q의 물리적 의미와 한계 (Limitations에 그대로)
- $q=a d^2$는 **정면 투영 면적 × 거리²** = 물체의 실제 단면적에 비례. 회전하면 단면이 변하므로 강체 크기 보존의 proxy로는 불완전 → **이번 논문은 $q$의 변화를 사건으로 주장하지 않고** 설명 변수·정규화의 재료로만 쓴다(크기 성분 미구현).
- $d$는 MoGe의 상대 깊이(프레임별 스케일) → 같은 프레임 안 비교(앞/뒤)는 타당, 프레임 간 비교는 `frame_scale_series`로 보정. 보정 실패 시 $o=0$.
- 개수·내용물: 정의만. 내용물의 마스크 비율은 부피가 아니라 투영 비율이며 LabPics류 분할이 필요(향후).
- 잔차 적분 단위: $s$는 무차원(NLL); $m$은 [면적비 × s]. "심각도"라고 부르지 않는다. 사람 심각도와는 상관만 본다.
- 앙상블 분산은 P2; 쓰면 보정 곡선(예측 구간 적중률) 없이는 "불확실성"이라 부르지 않는다.

### 6.4 구현 대응
- $h$: 5차원 수작업 요약(마지막 $\log q$, 마지막 가시 후 경과 s, 현재 가시 런 길이, 영상 내 평균 $\log q$, 트랙 신뢰 c_trk 평균). GRU 변형은 ablation.
- $p_\theta$: **로지스틱(가시성) + 선형-가우시안(크기)**, 입력 $[h, z]$ 약 20차원 → 파라미터 ~50. 2단계 보정기: $[\max S, \sum S, \text{duration}, m]$ → 로지스틱(5 파라미터), 매칭된 P 트랙 창으로 학습(P1).
- 학습: CN train(581) + CN val은 τ·정규화에만. 장면 5겹 CV에서 정규화 통계·τ·어휘 모두 fold-train에서만.
- 코드: `matter/state_series.py`(추출), `scripts/56_state_series.py`, `scripts/57_normal_dynamics.py`(학습·놀람·사건), `scripts/58_event_eval.py`(§9), 기존 `44_rave_eval.py` 확장.

---

## 7. Final Methodology

```
입력: 영상 + 생성 캡션
① 지각 (동결, 기존 raw 재사용): SAM 3.1 트랙(캡션 명사 + hand 등 8 + [P1: 어휘 확장]) · DINOv2 재연결 · MoGe-3 깊이 · RAFT 흐름
② 영역 집합: 모든 트랙(hand·faucet·stream 제외 = 설명용) + 손 주변 영역(P1) ; 중복 병합(IoU≥0.5 동일 명사)
③ 상태 시계열: v, a, d, q, h, z, o  (§6.1)  → work/state/<vid>.npz
④ 정상 역학 p_θ (CN 학습) → 놀람 s → 창 합 S → 사건(물체, 시점, 종류, m, z)
⑤ [P1] 보정기 g(S 통계) ; [맥락] VideoMAE + 사건 통계 융합
출력: 사건 목록 + 영상 점수(max S 또는 g)
```

각 subsection(논문 Method)에 들어갈 내용:
- **7.1 Perception (from prior work)**: SAM 3.1, DINOv2, MoGe-3, RAFT — 전부 동결. 새 것 없음. 캡션 명사 + 손·도구 프롬프트; 도구 트랙은 이제 **판정 대상**(변경점). 중복 병합(변경점).
- **7.2 Object state and explanations (ours)**: §6.1의 $v,q,z,o$. 3D 가림(앞/뒤 깊이 + 흐름 도착)은 v2geo §21에서 가져옴; 손 겹침·가장자리·카메라 스케일·물줄기는 기존 코드 재사용.
- **7.3 Normal dynamics and surprise (ours)**: §6.1 수식, CN 학습, z-정규화, 창 합, NMS, 사건.
- **7.4 Calibrator and video score (ours, minor)**: P1.
- **7.5 What is learned / what is not**: 학습 파라미터 ~50(+5). 임계값은 τ 하나(val CN FPR). 전문가 문장은 추론에 없음.

---

## 8. Complete Experimental Design

### 8.1 실험 목록

| ID | 질문/가설 | 비교 | 통제 | 데이터·라벨 | 지표 | 실행/코드 | 현재 | 성공 기준 | 실패 해석 | 비용 | 우선 | 논문 위치 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **E-A1** | H5: 위반 물체는 캡션 밖·손 안에 농축 | P vs HN | — | 전문가 문장(train+val), 52·55 | 캡션 밖 비율, in_hand 비율, 층별 | 52, 55 (있음) | 63%, 13.9 vs 4.5% | 서술적 | — | 0 | **P0** | Results §1, Fig 3 |
| **E-A2** | 2D 가림 규칙이 P를 버린다 | v1b 보류 사유 | — | val | 보류 사유 분포 P/CN | 48 (있음) | occluded P 57/CN 51 | 서술적 | — | 0 | P0 | Results §1 |
| **E-B1** | H1: 커버율 | 캡션 트랙 / +도구 / +손 영역 / [+어휘] | 같은 raw | train+val P with time | 전문가 물체가 후보 영역에 드는 비율(동의어·정확 두 벌), CI | 56 + `58 --coverage` | 37% (52) | 도구+손으로 ≥ 50% (근거: 적중률 20%의 산술 전제, §8.4) | 손 가설 기각 → 어휘/CoTracker | CPU 1h | **P0** | Results §2, Tab 2 |
| **E-C1 (MVE)** | H2: 설명 조건부 놀람이 시점을 짚는가 | MATTER-S(놀람) vs 우연, M0-sw, 추적 끝(검증 없음), v1b 규칙, **규칙 두 줄 수정(도구+복귀)**, 전역 VAD | 같은 raw, 같은 τ 절차(val CN FPR 10%) | val P with time, CN·HN val | ±0.5 s 적중률(주), ±1.0, tIoU≥0.5, 물체 일치(정확/동의어), 정상 영상 사건/편, 가림 해제 기준 적중 | 56, 57, 58 | 4.8% (v1b) | 적중률 > 우연·모든 기준선, 차이 CI 하한 > 0; 사건/편(CN) ≤ v1b | 놀람 신호 없음 → §14 시나리오 B | CPU 1일 | **P0** | Results §3, Tab 3 |
| **E-C2** | H3: 설명 변수 절제 | z 전체 / z 없음 / 2D 겹침만 / 3D 가림만 / 카메라만 | 동일 | 동일 | 동일 | 57 `--ablate` | — | z 전체 > 부분 (CI) | 설명 변수 무용 → "놀람=마스크 통계" | CPU 2h | **P0** | Results §4, Tab 4 |
| **E-C3** | 모델 계열 | 로지스틱 / GRU / f=0(차분만) / 상수 | 동일 | 동일 | 동일 + CN 사건/편 | 57 `--model` | — | 로지스틱 ≥ f=0 | 학습 불필요 → 더 단순 | CPU 2h | P1 | Results §4 |
| **E-C4** | 보정기 효과 | S 통계 로지스틱 유/무 | 동일 | 매칭 P 트랙 창 | 동일 | 57 `--calib` | — | 유 > 무 | 라벨 불필요 | CPU 1h | P1 | Results §4 |
| **E-D1** | H4: 영상 단위 맥락 | M0, 캡션 TF-IDF, 생성기-ID, MATTER-S max, 융합, VideoCon-Physics | 기존 cf 특징 | P/HN/CN | E1–E4 AUROC·AP, J, within-scene AUROC·쌍 비교, FPR 고정 검출률 | 10, 48 확장, 44 | 0.654/0.739/0.52 | 서술적 | — | CPU 2h | P0 | Results §5, Tab 5 |
| **E-D2** | 생성기 교란 | model별 P/CN 분포, 생성기-ID AUROC | — | 메타데이터 | 분포표, AUROC | 48 확장 | — | 보고 | — | CPU | P0 | Appendix |
| **E-E1** | 어휘 확장 가치 | 빈도 상위 3 vs 조건부(캡션→명사) vs 학습 A | — | train 문장 | recall@3, 커버율 | 59 | — | 조건부 > 빈도 +10%p | 빈도만 채택 | CPU | P1 | Appendix / Tab 2 |
| **E-E2** | 재추적 효과 | raw vs raw+어휘 | — | val+P subset | E-B1·E-C1 지표 | 04 extra, 56–58 | — | 커버율·적중률 ↑ | 생략 가능 | GPU 추정 4–6 h(미확인) | P2 | Results §2 한 행 |
| **E-F1** | P-H 사람 검증 | 모델 무관 GT | 블라인드 | 100 P(층화 무작위) | 적중률 재계산, κ(중복 20) | 검증지 | — | P-H와 전체 차이 보고 | — | 사람 2×3h | P1 | Results §3 한 행 |
| **E-G1** | DINO 외관 채널 | z + 패치 유사도 | 동일 | val | E-C1 | 56 `--dino` | — | 추적 오류 사례 감소 | 생략 | GPU 추정 1 h(미확인) | P2 | Appendix |
| **E-H1** | 심각도 상관 | m, max S vs 심각도 | — | P test | Spearman(Fisher-z), τ-b | 58 | — | 보고 | — | CPU | P2 | Appendix |
| **E-T** | test 1회 | 동결된 전부 | — | test | 전부 | 44/58 `--split test` | — | — | — | CPU | P0 | 전체 |

### 8.2 Minimum Viable Experiment (= E-B1 + E-C1, 기존 raw만)
1. `56_state_series.py --no-dino` : raw(v1b 재측정에 쓴 것) → 상태 시계열. CPU, 영상당 ~1 s 추정.
2. `57_normal_dynamics.py --model logistic` : CN train 학습 → val 전체 놀람·사건.
3. `58_event_eval.py` : 커버율, 적중률, 기준선(우연·추적 끝·v1b 규칙·규칙 두 줄 수정·M0-sw는 45의 기존 결과 있으면 재사용), CN 사건/편, bootstrap.
이 셋이 돌면 **H1·H2의 1차 답**이 나온다. 전역 VAD 기준선은 DINO가 필요하므로 P1로 분리(E-C1에 나중에 행 추가).

### 8.3 Ablation 최소 집합
E-C2(설명 변수 4 변형) + E-C3(모델 3 변형) + E-C4(보정기 유/무) = 8 실행, 전부 CPU.

### 8.4 게이트 (재정의: 절대값 → 상대 기준)
| 게이트 | 측정 | 기준 | 근거 |
|---|---|---|---|
| G1 커버율 | E-B1 | 도구+손 영역 ≥ 50%, CI 하한 > 37% | 적중률 20%는 커버 50% × 조건부 40%의 산술 전제; 37%는 현재값 |
| G2 신호 | f=0 차분 놀람으로 전문가 창 내 max 놀람의 CN 분위수 | 중앙값 ≥ CN 90분위 | "우연보다 확실히 위" — 10%가 우연 기대 |
| G3 분리 | 전문가 창 vs CN 무작위 창, 채널별 AUROC | 최대 채널 ≥ 0.6 | 0.5=무정보; 0.6은 V-JEPA2 프로브(0.58)보다 조금 위 — 절대 기준 아님, **통과 ≠ 가설 성공** |
| G0 어휘 | 캡션 밖 전문가 명사 상위 50 커버율 | 보고만(채택 기준은 E-E1의 +10%p) | — |
게이트는 MVE 진행 여부를 정하는 것이지 H를 입증하지 않는다. 통과·실패 모두 기록.

---

## 9. Evaluation Protocol

### 9.1 사건 추출 (연속 점수 → 사건, 고정 알고리즘)
1. $S_{k,t}$ 창 합(0.5 s). 2. 물체별 local maxima. 3. τ: val CN에서 **영상당 사건 수 ≤ 0.1**이 되는 S 값(FPR 10%에 해당). 4. NMS 0.5 s. 5. 영상 점수 = max S (τ 무관). AUROC는 τ 없이, 정밀도·재현율·오탐률은 τ로.

### 9.2 사건 단위 지표 (test P with time; N = 시점 있는 전문가 사건 전부, 예측 없으면 miss)
- **시점 적중률**: 영상당 최고 사건 시각이 어떤 전문가 시각 ±0.5 s(주)/±1.0 s. 구간 라벨은 tIoU≥0.5(주)/0.7.
- **물체 일치**: 정확(정규화 명사) / 동의어(표 동결·부록 공개). 손 영역 사건은 **시점 열에만** 포함, 물체 열에서 제외하고 수를 적는다.
- **공동(물체+시점)**: 둘 다 일치.
- **E5 정밀도·재현율·AP**: ±0.5 s 일대일 Hungarian, 세 수준(시간/+종류/+물체), n/N 병기. AP는 S 내림차순.
- **Recall@K**: 영상당 상위 K=1,3 사건.
- **정상 영상 오탐률**: CN·HN test 영상당 사건 수(τ), 분포.
- **지연**: 가림 해제 시각 기준 적중률을 별도 열.
- **기준선 공정성**: M0-sw는 시점만 내므로 **시점 열에서만** 비교(사전등록 §19 그대로). 물체 열은 MATTER·추적 끝·규칙만.
- **관측 가능성**: 영상당 "판정 가능"(후보 영역이 하나라도 관측됨) 비율과, 가능한 영상에서의 적중률 = B′ 조건부(사전등록). 포기(abstention) 지표는 쓰지 않음(연속 점수).

### 9.3 영상 단위 (맥락)
E1–E4 AUROC·AP, J(τ), within-scene 쌍 비교 정확도·AUROC(같은 원본 장면의 P vs N 쌍), FPR 10% 검출률, Cohen's d. 기준선 §8 E-D1. J의 외부 비교는 각주.

### 9.4 정도·불확실성 (P2)
Spearman(Fisher-z 평균)·τ-b (P 안에서만); 앙상블 구간 적중률.

### 9.5 통계
원본 장면 단위 bootstrap 2,000회 95% CI; 차이의 CI; 시드 3(학습 요소). val 결과는 **설계 결정에 이미 쓰였으므로 확증이 아님**을 본문에 명시; test 1회만 확증.

### 9.6 P-H 100
- 표본: test가 아닌 **val+train P with time**에서 층(존재/강체, 존재/비강체, 기타 패턴) 비례 무작위 100. 모델 예측과 무관.
- 평가자: 혜진 50 + 자연 50, **중복 20**(κ).
- 작업: 영상 전체를 보고 **모든** 보존 사건(물체, 시각, 종류)을 적는다 → 전체 recall 평가 가능. 전문가 라벨과의 차이도 기록.
- 블라인드: 모델 출력 비공개.
- 편향 주의: "모델이 낸 사건만 확인"하는 방식은 쓰지 않는다(정밀도만 재고 재현율을 못 잼).

### 9.7 CV 누설 점검
fold마다: 어휘 상위 50·조건부표, CN 정규화 통계, τ, 보정기, M0-sw 규칙 — 전부 fold-train에서만. 검증 스크립트가 fold id를 로그에 남긴다.

---

## 10. Claim–Evidence Matrix

| ID | 논문 주장 (영문) | 근거 | 실험 | 현재 | 추가 필요 | 표/그림 | 수준 | 대체 주장 |
|---|---|---|---|---|---|---|---|---|
| CL1 | Video-level scores — ours, VideoMAE, and the MLLM critics reported by Physion-Eval — do not separate permanence violations from clean generations, and a caption-only model does as well. | 0.654 vs 0.739; within-scene 0.52; MLLM J 9.8% [V] | E-D1 | val | test | Tab 5, Fig 5 | **입증(val)** → test 확증 | — |
| CL2 | Experts' violated objects are mostly absent from the generation prompt and concentrated in hand–object interaction. | 63%; in_hand 13.9 vs 4.5% | E-A1 | 있음 | test 재확인 | Fig 3, Tab 1 | **입증** | — |
| CL3 | A 2D occlusion rule discards most true vanishings. | occluded P 57% | E-A2 | 있음 | — | Results §1 | 입증 | — |
| CL4 | Judging tool tracks and a hand-neighbourhood region raise coverage of expert objects from 37% to [TBD]. | — | E-B1 | — | MVE | Tab 2 | **예정** | "coverage remains the binding limit" |
| CL5 | Explanation-conditioned surprise localizes the moment of a violation better than chance, a sliding-window classifier, the raw tracker, and the rule-based verifier. | — | E-C1 | 4.8% (규칙) | MVE | Tab 3, Fig 4 | **예정 (핵심)** | CL5′: "surprise recovers the events the rules held, at [TBD] false events per clean video" 또는 부정 결과 |
| CL6 | Explanation variables are necessary: removing 3D occlusion or camera terms lowers localization. | — | E-C2 | — | ablation | Tab 4 | 예정 | "surprise ≈ mask statistics" |
| CL7 | The detector learns from clean videos only; ~50 parameters, one threshold. | 설계 | — | — | — | Method | 사실 | — |
| CL8 | Identity transformations are a blind spot of both the label taxonomy and mask-based detection. | 5.2%, HN_rest 189 | 55 | 있음 | — | Discussion | 관찰 | — |
| CL9 | Learned vocabulary expansion recovers [TBD] of out-of-caption objects. | — | E-E1/E2 | — | P1/P2 | Tab 2 행 | 탐색 | 삭제 가능 |
| CL10 | Event magnitude correlates with expert severity (ρ=[TBD]). | — | E-H1 | — | P2 | Appendix | 탐색 | 삭제 가능 |

핵심 주장과 연결되지 않아 **제거한 실험**: 합성 양성, 크기·개수·내용물 사건, 앙상블 보정(P2로 강등), Qwen 재현(P2).

---

## 11. Detailed Paper Blueprint (CVPR 4–8 pages)

### Title
- (a) *MATTER: Localizing Object-Permanence Violations in Generated Video with Explanation-Conditioned Surprise* — 입증 가능 범위(존재)와 메커니즘을 정확히 말함. **채택.**
- (b) *Generated Videos Lose the Objects They Invent* — C2를 앞세움; 방법이 없어 보임. 부제로만.
- (c) *What Vanished, When, and Why* — 매력적이나 "why"는 설명 변수 기록이지 인과 설명이 아님. 부제 후보.
최종: **(a)**, 부제 없이. (결과가 CL5 부정이면: *Why Video-Level Scores Miss Object-Permanence Violations in Generated Video: An Object-Level Analysis* 로 전환, §14.)

### Abstract (placeholders)
Video generators routinely violate object permanence: a spoon vanishes under a hand, a second bowl appears. Evaluators that score a whole video cannot say which object broke the rule or when, and on Physion-Eval the best multimodal critics miss 90% of egocentric glitches. We show that video-level scores are dominated by scene priors — a caption-only model matches a fine-tuned VideoMAE (0.74 vs 0.65 AUROC) and both collapse within a scene — and that experts' violated objects are mostly props the generator invented beyond the prompt (63%), concentrated in hand–object interaction. We therefore localize instead of classify: MATTER tracks every object candidate, records for each frame the explanations a physically consistent video would offer for a change of visibility — 3D occlusion, frame exit, camera motion — and learns, from clean generated videos only, the normal dynamics of visibility and apparent size conditioned on those explanations. The negative log-likelihood of what is observed is an object-level, explanation-conditioned surprise, whose peaks are events with an object, a time and a recorded explanation. With Physion-Eval's 0.1 s timestamps we define the first event-level protocol for this task. MATTER places the event within ±0.5 s of the expert in [TBD]% of videos (chance 7%, sliding-window VideoMAE [TBD]%, rule-based verification 5%), at [TBD] false events per clean video, and ablations show the 3D explanations are necessary. We release the protocol, the failure anatomy and the code.

### Introduction (문단별 논리 + 근거)
1. 문제: 생성 영상의 물리 위반, 83–94% [Physion-Eval V]. 예: 포크가 손 아래서 사라짐(00068 프레임).
2. 중요성: 생성 영상을 시뮬레이터·학습 데이터로 쓰려면 위반을 **찾아내야** 한다(PhysicsLENS 서론 [V]); 포렌식적으로 "어디가 틀렸나"가 필요.
3. 영상 단위 평가의 한계: MLLM J 9.8% [V]; 합성 벤치마크에서도 단일 백본 AUROC ~0.6 [GeoPhys V]; 놀람이 위반 자리에서 나지 않음 [localized VoE V]; 우리 데이터에서 캡션만 0.739 (E-D1).
4. 구체적 gap: 어느 물체·언제의 수치 평가 부재(§4.2); 가림 등 정상 설명과 위반의 분리 부재.
5. 왜 물체 중심 관측이 필요한가: 위반은 물체 하나·0.5 초(E-A1); 풀링이 지운다(readout 논문 [V]); 2D 겹침 규칙이 57%를 버림(E-A2).
6. 왜 정상 역학과 놀람인가: 라벨 잡음(0.719)과 과적합(47) → CN만으로 배우는 VoE(PLATO/ADEPT/V-JEPA [B/V]); 단 설명 변수를 조건으로.
7. 제안: 7절 한 문단.
8. Contributions: C1·C2·C3 세 줄(§4.3).

### Related Work (문제 연결형)
- 물리 위반 평가기(영상 단위): VideoPhy·VideoPhy-2 [B], PhyProbe [V], PhyGenEval [B], PhysicsLENS [V], PhyDetEx [V], Physion-Eval [V] → 모두 영상 단위; 우리는 사건 단위.
- 기대 위반(VoE)과 물체 중심 모델: IntPhys/IntPhys 2 [V], PLATO/ADEPT [B], V-JEPA [V], localized VoE [V], jepa-surprise [V], GeoPhys [V] → 합성·설명 변수 없음.
- 규칙·측정 기반: PVBench [B], VeriPhy/PIVOT [초안 인용, 확인 필요] → 가림 없음.
- 생성 영상 탐지·국소화: ReStraV [V], readout [V], VidForensics-M1 [V], VICA [V] → 진위·편집, 물리 아님.
- 이상 탐지: Liu 2018 [B], Sultani 2018 [B] → 전역 분포 이탈; 우리는 보존 설명 잔차.

### Problem Formulation → §6.1 그대로.
### Method → §7.
### Experimental Setup
데이터(9,569; 분할; 생성기 5; 라벨 P/HN/CN 정의와 LLM 라벨 정확도 0.719; 12,718 vs 9,569 설명), 기준선, 학습 설정(CN만; ~50 파라미터; τ), 지표(§9), 통계(§9.5), 자원(GPU 4×, raw 재사용; 새 GPU 없음 for MVE). **"전문가 라벨 활용 변경" 문단**: v1(규칙)은 채점에만; v2는 어휘·보정기 학습에 추가 사용, 추론 입력은 불변.

### Results (연구 질문 순)
§1 Where generators fail (E-A1, A2; Fig 3) → §2 What can be observed (E-B1; Tab 2) → §3 Localizing events (E-C1; Tab 3, Fig 4) → §4 What matters in the detector (E-C2–C4; Tab 4) → §5 Why video-level scores stall (E-D1; Tab 5, Fig 5). 각 절에 "주장 범위" 한 문장.

### Discussion and Limitations
놀람 ≠ 물리 위반(모델 오차·추적 오류·분포 이동, §6.2); 가림 동시 위반의 지연; 지각 오류(작은 물체, 흔들림); 관측 불가능(화면 밖); 라벨 잡음·HN 정의; 계산(영상당 116 s 지각); 강체 존재만 입증, 액체·크기 미구현; CN도 생성 영상; 시간 해상도 8 fps; 동의어표.

### Conclusion
입증된 것만: (CL1–CL3 확정) + (CL4–CL6 결과에 따라). 일반화·성능 향상 단정 금지.

---

## 12. Table and Figure Specifications

| # | 제목 | 메시지 | 위치 | 데이터 | 실험 | 구성 | 생성 가능 | 추가 필요 |
|---|---|---|---|---|---|---|---|---|
| **Fig 1** | Teaser | "영상 점수는 같은데(0.5x), 물체 하나의 가시성이 설명 없이 끊긴다" | p.1 | 00067 또는 00068 프레임 6장 + 물체별 v(t) 띠 + z(손 겹침) 띠 + S(t) 곡선 + 전문가 시각 마커 | E-C1 | 3단: 프레임 띠 / 가시성·설명 띠 / 놀람 곡선. 기존 53 타임라인 코드 확장 | 프레임·띠 가능, S는 MVE 후 | 57 |
| **Fig 2** | Method | 관측 → 설명 변수 → 정상 역학 → 놀람 → 사건 | Method | 도식 | — | 모델 이름 나열 금지. 세 상자: Observe (v,q,o) / Explain (z: occlusion-3D, exit, camera, hand) / Surprise (p_θ from CN; −log p) → event card | 가능 | — |
| **Fig 3** | Failure anatomy | 63% 캡션 밖, 손 농축, 보류 57% | Results §1 | 52·55·48 | E-A1/A2 | (a) 깔때기 815→305→227→49; (b) P vs HN 막대(in_hand, hand_scene, transform); (c) 보류 사유 P/CN | **가능 지금** | — |
| **Fig 4** | Qualitative events | 성공·지연·실패 3열 | Results §3 | val 사례 | E-C1 | 각 열: 프레임 3장 + S 곡선 + z 기록 + 전문가 시각 | MVE 후 | 57 |
| **Fig 5** | Within-scene | 영상 점수가 장면 안에서 무너짐 | Results §5 | val/test | E-D1 | 전체 AUROC vs within-scene, 모델별 점 + CI | 가능(48 확장) | — |
| **Tab 1** | Data & labels | 분할·층·라벨 정확도 | Setup | videos.pkl, 55 | — | 행: split × P/HN/CN/P_out; 열: n, 장면, 시점 있는 n, 존재 층 n | 가능 | — |
| **Tab 2** | Coverage | 커버율 전/후 | Results §2 | E-B1 | 행: 캡션/ +도구/ +손/ [+어휘]; 열: 정확, 동의어, CI | MVE | 56/58 |
| **Tab 3** | Event localization (main) | H2 | Results §3 | E-C1 | 행: 우연, 상수, 추적 끝, v1b 규칙, 규칙 수정, M0-sw, 전역 VAD(P1), MATTER-S; 열: hit±0.5, ±1.0, tIoU≥0.5, 물체 정확/동의어, 공동, CN 사건/편, HN 사건/편, 판정 가능률 | MVE | 57/58 |
| **Tab 4** | Ablation | H3 | Results §4 | E-C2–C4 | 행: z 변형 4 + 모델 3 + 보정기 | MVE+ | 57 |
| **Tab 5** | Video-level context | H4 | Results §5 | E-D1 | 행: M0, 캡션만, 생성기-ID, MATTER-S, 융합, VideoCon; 열: E1–E4, within-scene, J(각주: Physion-Eval MLLM) | 대부분 가능 | 융합만 |
| App | 보류 사유 상세, 생성기 분포, 동의어표, P-H 결과, 심각도 상관, 개발 결과(v1/v1b/v2geo 전부), 실행 명령 | — | 부록 | — | — | — | — | — |

본문 필수: Fig 1·2·3·4, Tab 1·3·5 (+Tab 2·4 공간 되면). 나머지 부록.

영문 캡션 초안:
- Fig 1: *A permanence violation is a local event. (top) Frames of a Physion-Eval video; (middle) visibility of each tracked object and the explanations available at each frame (hand overlap, 3D occlusion, frame exit); (bottom) MATTER's explanation-conditioned surprise. The bowl's visibility ends at 2.7 s with no explanation and does not return; the expert marked 2.6 s. A video-level classifier scores this clip [TBD].*
- Fig 3: *Where generators fail. (a) Of 815 expert-described vanish/appear events, the object is among the caption nouns in 37%. (b) Expert sentences of P versus HN videos: hand-held objects are 3× enriched. (c) Share of candidate events held by the 2D occlusion rule, P versus CN.*
- Tab 3: *Event localization on Physion-Eval test. Hit: the method's top event lies within the tolerance of an expert time; object: its noun matches (exact / synonym table); false events per clean (CN) and hard-negative (HN) video at the threshold fixed on validation. Scene-bootstrap 95% CIs. Sliding-window VideoMAE predicts a time only.*

---

## 13. References

[V] = 이번 세션에서 페이지/원문 확인. [B] = 서지 확인, 초록 재확인 필요(자연 문서 또는 기존 bib). 인용 전 [B]는 반드시 한 번 더 열 것.

1. [V] Zhang et al., *Physion-Eval: Evaluating Physical Realism in Generated Video via Human Reasoning*, arXiv:2603.19607 (2026). https://arxiv.org/abs/2603.19607 — MLLM J 19.1/9.8%, 생성기 실패율, 메타데이터 필드, 시점 정성 평가.
2. [V] Garrido et al., *Intuitive physics understanding emerges from self-supervised pretraining on natural videos*, arXiv:2502.11831 (2025). — surprise 정의, max > mean, IntPhys 98/GRASP 66/InfLevel 62, 한계(가림, 3–4 s).
3. [V] Assran et al., *V-JEPA 2*, arXiv:2506.09985 (2025); Mur et al., *V-JEPA 2.1*, arXiv:2603.14482 (2026). — 체크포인트·밀집 특징.
4. [V] *Probing Where Surprise Happens: Localized Violation-of-Expectation Evaluation of Video World Models*, arXiv:2611.18979 (2025). — 놀람의 국소 불일치.
5. [V] *When Does Latent Prediction Error Support Physical Surprise Claims in Video World Models?*, arXiv:2611.01815 (2025). — V-JEPA2 프로브 0.579(IntPhys2, 장면 CV).
6. [V] Internò et al., *GeoPhys: The Geometry of Physical Plausibility*, arXiv:2606.20707 (2026). — 5 신호, AUROC 57–61 단일, 0.25 s/영상, 코드.
7. [V] Internò et al., *AI-Generated Video Detection via Perceptual Straightening* (ReStraV), NeurIPS 2025, arXiv:2507.00583.
8. [V] Cui et al., *Rethinking the Readout: Unlocking Video Backbones for AI-Generated Video Detection*, NeurIPS 2026, arXiv:2607.15321. — 풀링이 패치 시간 역학을 지움.
9. [V] *PhysicsLENS: Diagnosing Physical Property Blindness in Video Generation Models*, arXiv:2610.01162 (2025). — 측정 신호+VLM, MASS 언급.
10. [V] Wang, Wang, Zhang, *PhyDetEx*, arXiv:2512.01843 (2025).
11. [V] NVIDIA, *PhyProbe* (project page) — 쌍 비교 82.4, ρ 0.458, 시점 평가 없음.
12. [V] *VidForensics-M1*, arXiv:2608.11201 — tIoU 0.7.  [V] *VICA*, arXiv:2611.28485 — 토큰 IoU/F1, AUROC/AP.
13. [V] Bordes et al., *IntPhys 2*, arXiv:2506.09849 (2025).
14. [V] *Tracking Is Not Permanence*, arXiv:2610.07355 (2025) — V-JEPA 2 IntPhys 87.2 (재현 84.2).
15. [B] Piloto et al., PLATO, Nat. Hum. Behav. 2022, doi:10.1038/s41562-022-01394-8.
16. [B] Smith et al., ADEPT, NeurIPS 2019.
17. [B] Liu et al., *Future Frame Prediction for Anomaly Detection*, CVPR 2018, arXiv:1712.09867.
18. [B] Sultani et al., CVPR 2018, arXiv:1801.04264.
19. [B] Gururangan et al., NAACL 2018; Geirhos et al., Nat. Mach. Intell. 2020.
20. [B] Riochet et al., IntPhys 2019, arXiv:1803.07616.
21. [B] Bansal et al., VideoPhy (ICLR 2025, arXiv:2406.03520); VideoPhy-2 (ICLR 2026, arXiv:2503.06800).
22. [B] PVBench; VeriPhy; PIVOT; "hedra"(VLM fine-tuned on Physion-Eval, 36% @10% FPR) — 초안 bib에 있음, **원문 재확인 필수**.
23. 모델: SAM 3.1, DINOv2, MoGe-3, RAFT, VideoMAE (arXiv:2203.12602 [V, 12/11 리뷰]) — bib 기존 항목.

---

## 14. Alternative Research Scenarios

| 시나리오 | 유지 | 제외 | 추가 분석 | 논문 방향 |
|---|---|---|---|---|
| A. 어휘 확장 성공, 잔차(놀람) 실패 | C2·C3, 커버율 결과 | CL5·CL6 | 놀람이 왜 안 되나(CN 잡음 분포, 사례) | "What can be observed": 커버·관측 가능성 논문 + 부정 결과 |
| B. 놀람 유효, 추적 부정확 | CL5(조건부 B′에서), CL6 | 전체 적중률 주장 | 추적 오류 유형별 실패 | 조건부 결과 + 지각이 병목이라는 분석 |
| C. 영상 분류 ↑, 위치 ↓ | CL1 수정(융합 개선 보고) | CL5 | 어디서 분류가 오르는지(장면?) | 맥락 결과를 주 결과로 승격하되 지름길 검증 강화 |
| D. 위치 ↑, 영상 분류 낮음 | **본 계획 그대로** | 영상 단위 우월 주장 없음 | — | 채택 제목 |
| E. 강체 존재만 유효 | 그대로(입증 범위가 원래 존재) | 확장 주장 | 층별 표 | 제목 유지, Limitations에 명시 |
| F. 전반적 향상 없음 | C2·C3, 프로토콜 | C1 성능 주장 | 왜(관측 가능성·라벨·지각) | 제목 (b′) 분석 논문; 프로토콜·실패 해부가 기여 |

사후 기준 변경 금지: τ 절차·지표·동의어표·게이트는 이 문서 날짜로 고정.

---

## 15. Implementation and Execution Plan

| 날짜 | 작업 | 의존 | 자원 | 실패 시 |
|---|---|---|---|---|
| 토 02–08 | 56 CPU 부분(상태 시계열, raw 재사용) · 59(어휘 집계 G0) · 58 커버율(E-B1) | raw(v1b) | CPU | — |
| 토 낮 | 57(로지스틱 정상 역학, 놀람, 사건) · 58(E-C1 val, 기준선: 우연·추적 끝·v1b·규칙 수정; M0-sw는 45 결과 재사용 여부 확인) · 게이트 G1–G3 | 56 | CPU | G2 실패 → 시나리오 A/F 준비 |
| 토 밤 | 절제 E-C2·C3·C4 · E-D1 within-scene·생성기(자연) · [GPU: 56 --dino, 어휘 재추적 val subset — **선택**, 시간 추정 미확인] | 57 | CPU / GPU 선택 | GPU 미완 → P2 삭제 |
| 일 | P-H 검증(혜진 50·자연 50, 중복 20) · 논문 Results §1·§5, Fig 3·5, Tab 1·5 · 동결 파일 작성 | — | 사람 | — |
| 월 | **동결 → test 1회**(44/58) · Tab 2·3·4, Fig 1·4 · 본문 완성 | 동결 | CPU | 월 오전까지 동결 못 하면 test는 화 오전 |
| 화 | 발표 자료(10장) · 리허설 · 부록 | — | — | — |
| 수 | 발표 | | | |
| 목–토 | 리뷰 반영, 재현성 패키지, 제출(12/20) | | | |

- 캐시·체크포인트: raw(v1b) 전부 재사용; VideoMAE cf 특징 재사용; 새 학습은 ~50 파라미터(초 단위).
- 전처리 동일성: 56은 split 무관 동일 코드; τ·정규화는 train/val에서만 추정 → test 적용.
- GPU 시간은 **추정이며 미확인**(DINO 크롭 영상당 1–2 s, 재추적 프롬프트당 ~18 s는 04 로그 기준). 확정 사실처럼 쓰지 않는다.

---

## 16. Risks and Limitations
- 놀람 신호가 CN 잡음에 묻힘(G2) → 시나리오 A/F.
- 커버율 50% 미달 → 적중률 상한 낮음; 어휘 확장은 P1/P2라 월요일 전 반영 불확실.
- 라벨 잡음(0.719, κ 0.39) → P-H로 보정; HN 정의의 세 용도(E3 음성·E4 양성·학습 미사용)를 Setup 한 문단에 명시.
- 가림 동시 위반의 지연 → 지연 열 보고.
- 동의어표 → 동결·공개·정확 일치 병기.
- 시간: 하나라도 밀리면 P1·P2 전부 삭제. 본문은 P0만으로 쓰도록 §11 설계.
- 생성 영상 CN도 "정상"이 실사와 다름 → Limitations.

---

## 17. Reproducibility Checklist
- [ ] `results/freeze_1212.json`: τ, CN 정규화 통계, 동의어표 해시, 어휘(있으면), 보정기 가중치, M0-sw 규칙, 시드.
- [ ] 학습된 요소 저장: `results/normal_dynamics_<fold>.pt`(~50 파라미터), 보정기, (P1) 어휘 예측기.
- [ ] 처음 보는 영상 실행: `scripts/run_unseen.sh <video> <caption>` → 04(지각) → 56 → 57(동결 파라미터 로드) → 사건 JSON + 카드 PNG. README에 명령·예시 출력. (과제 요구 (a))
- [ ] held-out test 파일: 기존 `test_videos.txt` 유지.
- [ ] 데이터 문장은 해시만 공개; `statements_llm.pkl`·`miss_review.csv` 비공개.
- [ ] 모든 표의 CI 계산 스크립트와 bootstrap 시드.
- [ ] 사전등록 §23: 이 문서 요약 + 날짜 + "test 미열람" 서명.
- [ ] AI Usage Statement: Claude가 코드·문서 초안·문헌 조사에 쓰였음; 실험 설계 결정과 데이터 라벨 검증은 저자.
