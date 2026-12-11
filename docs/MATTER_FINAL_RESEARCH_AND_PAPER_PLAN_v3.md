# MATTER — Final Research and Paper Plan v3: Context-Aware Verification (Single Source of Truth)

작성 12/12 02:40. v2 원본 보존(`MATTER_FINAL_RESEARCH_AND_PAPER_PLAN_v2.md`). v3는 v2의 구조(수식 변수 e/o/v, 사건 4상태, 평가 정의, §14 학습 기록, §15 체크포인트, test 동결)를 **유지**하면서, 연구의 핵심을 "정상 가시성 예측의 놀람"에서 **"안 보이는 이유가 주변 물리적 맥락으로 설명되는지의 검증"**으로 되돌린다. v2에서 바뀌지 않은 절은 v2를 그대로 참조한다(§2.1, §2.7, §3 특징표, §6 평가 정의, §8 페이지, §14, §15).

표기: [V] 원문 확인, [B] 서지만 확인, `[TBD]` 미확보.

---

## 0. 변경 내역 (v2 → v3) 과 근거

| # | v2 | v3 | 근거 |
|---|---|---|---|
| 1 | 핵심 = 1단계 가시성 예측의 놀람 | 핵심 = **후보 사건의 맥락 검증**: 후보(가시성 변화) → 맥락 증거 벡터 C(공간·시간·관계·정체성, 사건 전후 창) → 검증기 p(설명됨 \| C). 1단계 모델은 C의 창을 1스텝으로 줄인 특수 경우로 남김(ablation 축) | 사용자 원 목적; ADEPT가 이미 관측 NLL=surprise [B] |
| 2 | 정상 역학을 모든 스텝(1→1, 0→0 포함)에서 학습, 전이별 동일 가중 | 검증기는 **후보(전이)에서만** 학습·평가 → 불균형·가중 왜곡 문제가 사라짐 | §5 #1 |
| 3 | occ3d·재분할·FR 고정 임계로 후보를 정의 | 후보 생성에 **임계 없음**(모든 전이 + 설명 해제 창); 임계는 하드 규칙 기준선에만 | §5 #3 |
| 4 | 맥락 = 1스텝 설명 변수 z | 맥락 = 4군 × 사건 전후 창(−1 s, +1 s): 공간(3D 가림 형성·해제, 경계, 이동 가능 영역), 시간(사건 전 움직임, 가림 과정, 이후 복귀/미복귀), 관계(손과의 상대 운동·"들림" vs "가려짐", 동반 이동, 용기), 정체성(같은 명사 트랙의 다른 위치 재발견, ID 전환, 재분할) | §1 |
| 5 | 주 가설 = 사건 위치 추정 | 주 가설 = **설명 가능한 가시성 변화와 실제 존재 위반의 구별**(Matched Context Pairs) + 그 결과로서의 위치 추정 | 사용자 §6 |
| 6 | 이름: Explanation-Conditioned Surprise | 방법 = **Contextual Permanence Verification (CPV)**; 내부 점수 = **context surprisal**; 제목 = *MATTER: Context-Aware Verification of Object Permanence in Generated Videos* | §3 |
| 7 | 실험 E-C0–C6 | 유지 + **E-X1~X8**(맥락 셔플, 군별 절제, 짝지은 맥락 쌍, 설명 이득, 공유 후보, 검증 절제, 재현율 깔때기, 추적 오류) | §4 |
| 8 | 정적 가림 미처리 | 3D 가림을 **상대 운동**(대상이 가림체로 들어가거나 가림체가 대상으로 옴)으로 확장 | §5 #4 |
| 9 | τ 최종 보정 | **OOF**(out-of-fold) 점수로 τ_e·τ_v 보정 후 전체 재학습 | §5 #10 |
| 10 | noun 단위 joint AP | 유지 + **인스턴스 모호성 비율** 보고(같은 명사 트랙 ≥2인 사건) | §5 #9 |

유지: v2 §2.1 변수, §2.5 사건 4상태(생성 규칙만 완화), §2.7 결측, §3 누설표(창 확장분 추가), §6 지표·임계 분리·P-H 120, §14·§15 전부, test 동결.
제거: 없음(v2 모델 비교는 창=1스텝 변형으로 흡수).

---

## 1. 현재 코드·v2에서 맥락이 쓰이는 방식 (검토)

| 맥락 | 원래 MATTER(v1/v1b/v2geo 코드) | v2 계획 | 평가 |
|---|---|---|---|
| **공간** | `occlusion_flags`(2D 겹침 30%), `occlusion_flags_3d`(앞/뒤 깊이 + 가림체 흐름 도착), `_leaving`/`leaving_by_flow`(경계+흐름), `geo_check`(revealed/open/flat/flow_exit/occluded_depth) | occ3d 점수, 2D 겹침, 손 겹침, 경계·외향 흐름, 카메라 스케일 — **1스텝 값** | 코드에는 창 단위(1 s 검사창) 논리가 있었는데 v2가 스텝 값으로 **약화**. 정적 가림체·대상 이동 미처리(코드도 동일) |
| **시간** | 검사창 persistent_s=1 s 안의 겹침·재분할 max; min_run·min_obs; revealed(직전 3프레임 겹침) | 이력 h(런 길이, 경과) + FR 상태 | "가림이 **형성되는 과정**"(겹침 비율의 증가 추세, 가림체 접근 속도)과 "해제 후 복귀 창"은 코드·v2 모두 **없음**(FR이 v2에서 처음 생김) |
| **관계** | 손·도구를 가림체로만; CONTAINERS 소속(액체용); `in_front`, `is_support` 가드(수위용) | 손 겹침 1채널 | "손에 **들린** 물체(함께 이동)"와 "손에 **가려진** 물체(손만 이동)"의 구분 **없음** — 설거지 영상의 핵심 구분. 용기 안으로 들어감(컵 안에 숟가락) 없음 |
| **정체성** | DINOv2 재연결(같은 명사, 간격 ≤1 s, 비용 IoU+위치+외관), 재분할(마지막 위치 크롭), 같은 명사 다른 트랙의 **마지막 위치 겹침**(v1b) | 재분할 점수 1채널 | "**다른 위치**에서 같은 물체 재발견"(ID 전환·이동 후 재등장)은 재연결이 1 s·위치 예측 안에서만 → 그 밖은 **미처리**. DINO 임베딩은 raw에 미저장(끝점만 계산 후 폐기) |

**약화·제거된 원래 검증**: (a) 1 s 검사창 단위의 종합 판정 → 스텝 값; (b) 재분할·같은 명사 겹침의 "찾았으면 추적 오류" 논리 → 채널 하나; (c) geo_check의 사유 태그(revealed/open/flat/flow_enter) → 수치로만. v3는 (a)(b)(c)를 **맥락 벡터의 명시적 성분**으로 복원한다.

---

## 2. Problem Formulation v3 (v2 §2.1 변수 위에)

### 2.1 Candidates (no learning, no thresholds)
A **candidate** $c=(k,\text{type},t)$ is any visibility transition of track $k$: $1\!\to\!0$ at $t$ (D), $0\!\to\!1$ at $t$ (A), or a **release window** $R$: a $v=0$ run whose start was overlapped by another mask and whose overlap ends at $t$ (the occluder leaves) while $v$ remains 0 — the failure-to-reappear candidate. Track starts at frame 1 and ends at frame $T$ are censored (no candidate). Every transition is a candidate; nothing is filtered here. (Hard rules, v1b, are a *baseline verifier* applied to the same candidates.)

### 2.2 Context evidence $C(c)$ (retrospective window $[t-W_b,\;t+W_a]$, $W_b=W_a=1$ s, from caches only)
| Group | Features (all computed at the object's last/first location propagated by flow; "pre" = before $t$, "post" = after) |
|---|---|
| **Spatial** $C_S$ | occ3d at $t$ (nearer surface, **relative** motion: occluder flow into location *or* object flow into occluder); 2D overlap at $t$; overlap **trend** pre (slope of overlap fraction over $W_b$); fraction of the location still covered at $t{+}W_a$; border distance and outward flow pre; depth validity; free space: fraction of $W_a$ frames in which the location is uncovered (→ "could have reappeared") |
| **Temporal** $C_T$ | object speed pre (flow in mask), acceleration; visibility run length pre; **post**: whether $v$ returns within $W_a$ (and when), overlap at return; for A: pre-appearance re-segmentation score at the first box; for D/R: re-segmentation max over post window |
| **Relational** $C_R$ | hand overlap pre/at/post; **co-motion**: correlation of object-box velocity with hand-box velocity over $W_b$ (carried vs occluded); object centre inside hand hull at $t{-}1$; hand leaves location during $W_a$ (release); container membership pre (object box inside a CONTAINER mask) and container's own visibility post; stream present |
| **Identity** $C_I$ | same-noun track starting within $W_a$ anywhere in frame (relocation candidate): its distance from predicted location, its first-frame size ratio; same-noun track overlapping the last location (v1b check); DINO re-link happened at $t$ (from `merged_from`); number of same-noun tracks alive (instance ambiguity); [P1] DINO patch similarity at the propagated location vs template |
Each feature carries a missing bit (v2 §2.7). Dimension ≈ 30.

### 2.3 Verifier (the probabilistic model, kept)
We model what **explained** visibility changes look like in context, from clean videos only, where by assumption every candidate is explained:
$$p_\theta\big(C \mid \text{explained},\ \text{type}\big)$$
fit on CN train candidates per type (D, A, R) as a whitened Gaussian (or 2–3-component GMM, chosen on CN val NLL). The **context surprisal** of a candidate is
$$u(c) = -\log p_\theta\big(C(c)\mid \text{explained},\text{type}(c)\big) - \text{median}_{CN}(\cdot),$$
i.e., how unlike any explained change this candidate's context is. A high $u$ means: the object stopped being visible and *nothing in its surroundings accounts for it*. Events = candidates with $u>\tau_e$ after NMS; each carries its context record $C(c)$ (the evidence), $t_v$, $t_c$ (for R: $t_c=t{+}W_a$), kind, magnitude.

Variants kept from v2 as ablations of this same object: window $W_b=W_a=1$ step (one-step), groups removed, Markov/history-only (C restricted to $C_T$ run lengths), supervised logistic (P-matched candidates vs CN candidates).

### 2.4 What is "one-step prediction" vs "retrospective verification" (명시)
One-step prediction (v2) asks $p(v_{t+1}\mid \text{past}, z_t)$: causal in the object's own visibility, allowed to see frame $t{+}1$ pixels. Retrospective verification (v3) asks, for a change that *did* happen, whether its surrounding context over $[t-1\,\text{s},\,t+1\,\text{s}]$ matches explained changes. Offline generated-video verification permits the latter; we use the latter as the method and report the former as an ablation (window = 1 step). Code: `56_state_series.py` emits per-frame state (unchanged); `57_verify.py` builds candidates and $C(c)$ from it and fits/evaluates the verifier.

### 2.5 사건 4상태와의 대응
UD = D candidate with high $u$; UA = A candidate with high $u$ (pre-appearance re-seg and border now inside $C$, not as hard gates); FR = R candidate with high $u$; XA = $v=0$ run censored at clip end or outside frame (no candidate; counted). Hard-gate version (v1b-style) = baseline.

---

## 3. 용어와 정체성

| 용어 | 뜻 | 선행 사용 | 판단 |
|---|---|---|---|
| Explanation-Conditioned Surprise | 설명 변수 조건부 예측 오차 | V-JEPA·ADEPT·PLATO의 surprise와 같은 축 [V/B] | 내부 점수 이름으로도 혼동 유발 → **폐기** |
| Context-Conditioned Surprisal | 맥락 조건부 −log p | 정보이론 용어; ADEPT의 관측 NLL과 형식 동일 [B: ADEPT 원문 확인 필요] | **내부 점수 이름**으로만: "context surprisal" |
| Contextual Permanence Verification | 후보 사라짐을 맥락으로 검증하는 절차 | 신규 | **방법 이름 (CPV)** |
| Contextual Physical Evidence | 사건에 붙는 맥락 기록 | 신규 | 출력물 이름: "evidence record" |
제목 *MATTER: Context-Aware Verification of Object Permanence in Generated Videos* — 검증 가능한 주장과 일치하는 조건: (i) 평가에 **설명됨 vs 위반 구별**(E-X3)이 주 결과로 있고, (ii) 맥락 군 절제(E-X2)가 있고, (iii) 출력이 증거 기록을 포함. 세 조건을 v3가 충족하므로 **채택**. 차별성은 이름이 아니라 E-X1~X3·X6로 입증한다: ADEPT/PLATO는 합성 장면에서 렌더러가 준 가림을 쓰고 생성 영상·관계·정체성 맥락이 없음; 우리는 추정된 4군 맥락이 실제로 설명/위반을 가르는지를 **실험으로** 보인다.

---

## 4. 추가 실험 (기존 cache, CPU) — 주장 연결

| ID | 실험 | 방법 | 뒷받침 주장 | 표/그림 | 우선 |
|---|---|---|---|---|---|
| **E-X1 Context shuffle** | 같은 유형(D/A/R)·같은 트랙 길이 구간의 다른 후보에서 C를 가져와 대입; u 재계산 | 사건 AP·matched-pair AUROC가 떨어지면 맥락이 실제 정보 | CL-V1 | Tab 4 행 | P0 |
| **E-X2 Group ablation** | $C_S, C_T, C_R, C_I$ 각각 제거 / 단독 | 군별 기여 | CL-V2 | Tab 4 | P0 |
| **E-X3 Matched context pairs (주 결과)** | 후보를 원인으로 층화: CN 후보에 휴리스틱 원인 라벨(가림: 겹침>0.5 & 복귀; 화면 밖: 경계; 추적 오류: 재분할 찾음/같은 명사 겹침; 들림: 손 동반 이동), P의 전문가 매칭 후보 = 위반. 각 원인층 vs 위반의 u AUROC; **정상 가림 오탐률(τ_e)과 위반 재현율을 따로** | CL-V1(핵심): 설명 가능한 변화와 위반을 구별 | **Tab 3-b, Fig 4** | P0 |
| **E-X4 Explanation gain** | 이력만 모델 대비 CPV의 u 차이를 후보 원인층·사건 유형별로 | 어디서 맥락이 이득인가 | CL-V2 | Fig 6 | P0 |
| **E-X5 Shared candidate evaluation** | 동일 후보 집합에 v1b 규칙 점수·Markov·이력만·1스텝·CPV·지도 로지스틱을 적용 | 후보 생성이 아니라 검증기가 차이를 만든다 | CL-V3 | Tab 4 | P0 |
| **E-X6 Verification ablation** | u만 / u + 하드 게이트(재분할·경계) / 하드 게이트만(v1b) | 학습 검증 vs 규칙 | CL-V3 | Tab 4 | P0 |
| **E-X7 Recall funnel** | GT 사건 → 물체 후보 있음 → 트랙 끊김 있음(±0.5 s) → 후보 생성 → u>τ_e → 최종 NMS 후 상위 | 누락 단계 | CL4 | Fig 3-d | P0 |
| **E-X8 Tracker error analysis** | CN 오탐 사건을 재분할·같은 명사 겹침·[P1] 패치 유사도·[P1] 사람 50건으로 분류 | 오탐의 원인 | Discussion | App | P0(자동) / P1(사람) |
기존 유지: E-C0(전이 분포, 이제 후보 유형 분포), E-C3(모델 계열), E-C5(지도), E-C6(정규화), E-D1/D2, E-F1.

핵심 가설 재정의 — **H2′**: among visibility changes, CPV's context surprisal separates explained changes (occlusion, exit, carrying, tracker miss) from true permanence violations (AUROC on matched pairs > 0.5 with CI; false events on normal occlusions lower than v1b at equal recall on true vanishings). H2(위치 추정)는 H2′의 귀결로 보고.

---

## 5. v2 기술 재점검 (답)

| # | 문제 | v3 처리 |
|---|---|---|
| 1 | 전이별 동일 가중이 정상 확률을 왜곡 | 검증기는 **후보에서만** 학습 → 1→1/0→0 불균형 자체가 사라짐. 1스텝 ablation에서만 가중/비가중 둘 다 보고(E-C6에 포함) |
| 2 | 비가중/가중 NLL·보정 비교 | 1스텝 변형에 한해 §14 로그에 둘 다; CPV는 유형별 밀도라 보정 = CN val에서 u 분위수 일치 확인 |
| 3 | 고정 임계로 후보 제거 | 후보 생성 무임계; occ3d·재분할·경계는 C의 연속 특징. 하드 게이트는 E-X6 기준선 |
| 4 | 정적 가림체 / 대상 이동 | occ3d를 상대 운동으로: 겹침 영역에서 (가림체 흐름 − 대상 흐름)의 접근 성분 > 0 또는 대상이 가림체 쪽으로 이동. 코드: `state_series`에서 계산(geo_check 수정 없음) |
| 5 | t+1 이후 재분할 vs 1단계 | v3는 회고 검증이 정의 → 창 안 미래 사용이 정의와 일치. 1스텝 ablation은 strict(재분할 제외) |
| 6 | 전체 영상 추적·DINO 재연결의 미래 정보 | 지각은 오프라인 전체 영상 처리임을 Setup에 명시; 모든 방법(기준선 포함)이 같은 트랙을 쓰므로 공정 |
| 7 | 발생 시각 vs 확인 시각 | 두 열 보고; 기준선도 $t_c$ 기준으로 같은 규칙; R 후보의 $t_v$는 구간 $[t_0,t_1]$로 두고 구간 tIoU로도 채점 |
| 8 | 트랙 시작 전 v=0 | "미관측(unknown)"으로 둠; A 후보의 C에 pre-appearance 재분할·경계·첫 크기 포함 → 검증기가 초기화 지연(설명됨)을 CN에서 배움; 재분할 미실행이면 결측 비트 |
| 9 | noun 기반 joint AP 과대 | 사건마다 "같은 명사 생존 트랙 수"를 기록; 모호 사건 비율과, 모호 사건을 제외한 AP를 병기 |
| 10 | 최종 모델 τ 보정 | 5겹 **OOF** u로 τ_e·τ_v 결정 → 전체(train+val) 재학습 모델에 적용; 동결 파일에 OOF 기준 명시 |

---

## 6. 논문 텍스트 수정분 (영문)

**RQ.** When an object in a generated video stops being visible, can the surrounding physical context — what occluded it, where it could have gone, what the hand did, whether it was found again — be measured well enough to tell an explained change from a violation of object permanence, and to say which object and when?

**Gap.** Violation-of-expectation methods score surprise without estimating the context that would explain a change; rule-based verifiers use a single 2D overlap; no method is evaluated on whether it separates explained disappearances from violations in generated video.

**Novelty.** (i) A verifier that measures four groups of context — spatial, temporal, relational, identity — around each visibility change from frozen perception caches, and learns from clean videos only what explained changes look like (context surprisal). (ii) A matched-context evaluation that scores exactly this separation, plus event-level localization on Physion-Eval timestamps. (iii) The failure anatomy (unchanged).

**Abstract (수정 문장만).** …We therefore *verify* instead of classify: for every change of an object's visibility, MATTER gathers the context a reviewer would check — whether a nearer surface moved over it, whether it reached the frame border, whether the hand that covered it carried it away, whether the same object was found elsewhere or re-segmented in place, and whether it returned once the occluder left — and scores how unlike any explained change in clean videos this context is. The event is reported with its evidence record. On matched candidates, MATTER separates occlusion, frame exit, carrying and tracker misses from true violations with AUROC [TBD], lowering false events on normal occlusions by [TBD]% at equal recall on true vanishings relative to the rule-based verifier; it localizes the moment within ±0.5 s in [TBD]% of videos (rules 4.8%, chance [TBD]%).

**Intro P6–P8 (교체).** (P6) The distinction that makes a disappearance a violation is contextual: the same visibility change is normal when a nearer surface moved over the object, when it crossed the frame border, when the hand holding it moved away with it, or when the tracker simply lost it — and a violation when none of these holds and the object does not return once the occluder leaves. Rule-based verifiers test one or two of these with fixed thresholds; surprise-based models test none explicitly. (P7) MATTER measures these contexts from frozen perception — 3D occlusion with relative motion, border and flow, hand co-motion, container membership, re-identification elsewhere and re-segmentation in place, and the post-occlusion window — and learns from clean videos what explained changes look like; a change whose context matches no explanation is reported as an event with its evidence. (P8) Contributions as §6 Novelty.

**Fig 1 (수정).** Top: frames. Middle: the bowl's visibility and, beneath it, the four context rows (nearer surface moving over it? at border? carried by the hand? found elsewhere / re-segmented? returns after release?). Bottom: context surprisal $u$ for each candidate; the one at 2.7 s has no explanation and $u$ is high; the one at 1.1 s (hand passes) is explained. Caption draft: *Verification, not classification. For each visibility change of the bowl, MATTER checks the context a reviewer would check (middle rows); the change at 2.7 s matches no explanation and the object does not return when the hand leaves, so it is reported as a violation with this record. The change at 1.1 s is explained by the hand and the object's return.*

**Fig 2 (Method).** Candidate (every visibility change) → Context (4 groups, ±1 s window, from caches) → Verifier (density of explained contexts, CN only) → Event + evidence record. One-step surprise and hard rules shown as degenerate cases.

**Results 순서.** §1 failure anatomy → §2 observability & recall funnel (E-B1, E-X7) → **§3 explained vs violation (E-X3, Fig 4, Tab 3-b)** → §4 localization (E-C1, Tab 3) → §5 what context matters (E-X1, X2, X4–X6; Tab 4, Fig 6) → §6 video-level context (E-D1). Discussion: tracker errors (E-X8), delay, identity blind spot, CN as "normal".

**Claim–Evidence 추가/수정.**
| ID | Claim | Exp | Status |
|---|---|---|---|
| CL-V1 | Context surprisal separates explained visibility changes (occlusion, exit, carrying, tracker miss) from true permanence violations (matched-pair AUROC [TBD]); shuffling context removes the separation. | E-X3, E-X1 | 예정(핵심) |
| CL-V2 | Spatial and relational context carry most of the gain; identity context mainly removes tracker-miss false events. | E-X2, E-X4 | 예정 |
| CL-V3 | On the same candidates, the learned verifier beats hard rules and history-only scoring; adding hard gates on top does not help. | E-X5, E-X6 | 예정 |
| CL5 | Localization (unchanged) | E-C1 | 예정 |
| CL4 | Coverage & funnel | E-B1, E-X7 | 예정 |

---

## 7. 유지 / 수정 / 추가 / 제거 (최종)

- **유지**: v2 §2.1 변수, §2.5 상태 이름, §2.7 결측, §3 누설 원칙(창 확장분 추가), §6 평가 정의(τ_e/τ_v 분리, joint AP, R@0.1FP, 손 영역 행, 두 우연, P-H 120), §8 페이지, §14 학습 기록(전이별 NLL 포함), §15 체크포인트·roundtrip·동결, E-C0/C3/C5/C6/D1/D2/F1.
- **수정**: 핵심 모델을 후보 단위 맥락 검증기로(§2); occ3d 상대 운동(§5 #4); 후보 무임계; τ OOF; 제목·용어(§3); Abstract/Intro/Fig1/Fig2/Results 순서(§6); 주 가설 H2′.
- **추가**: E-X1~X8; C의 관계·정체성 군(손 동반 이동, 용기, 다른 위치 재발견, 생존 트랙 수); 인스턴스 모호성 보고.
- **제거**: 없음. (크기 NLL·합성 양성·MIL은 v2에서 이미 제거.)

---

## 8. 일정 구분

| 구분 | 항목 |
|---|---|
| **P0 (CPU, 토~일)** | 56(상태 + 창 특징), 57(후보·C·검증기·u·사건), 58(평가), E-B1, E-C0, **E-X3**, E-C1, E-X1, E-X2, E-X5, E-X6, E-X7, E-X8(자동), E-C3/C5/C6, E-D1/D2, §14 로거, §15 저장·roundtrip, 동결, test 1회(월) |
| **조건부 GPU (토 밤, 시간 추정 미확인)** | DINO 패치 유사도 채널($C_I$ 보강, E-G1); 어휘 확장 재추적(val 부분집합) |
| **추후 연구** | 크기·개수·내용물 맥락, 손 영역 명명, 앙상블 불확실성, 심각도 상관, Qwen 재현, 사람 원인 라벨 확대 |

---

## 9. 결정
v3로 설계 고정. 코드 착수 순서: `matter/state_series.py`(프레임 상태 + 창 특징 계산 함수) → `56` → `57_verify.py`(후보·C·GMM/Gaussian·u·사건·ablation 스위치·로거·저장) → `58_event_eval.py`(E-X3 층화 포함). 이 문서 밖의 변경은 사전등록 §23 추가 항목으로만.
