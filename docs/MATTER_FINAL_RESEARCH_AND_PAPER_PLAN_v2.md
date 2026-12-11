# MATTER — Final Research and Paper Plan v2 (Single Source of Truth)

작성 12/12 02:30. v1(`MATTER_FINAL_RESEARCH_AND_PAPER_PLAN.md`)은 원본 보존. v2는 12/12 02:04 검토(9항목)를 반영해 **수식·사건 정의·평가 정의를 코드 수준으로 고정**한 판이다. test 라벨·결과 미열람, 기존 결과 파일 불변.

표기: [V] 이번 세션에서 원문 확인, [B] 서지만 확인(인용 전 재확인), `[TBD]` 미확보 수치. 영어 = 논문 그대로 쓸 문장.

---

## 0. 변경 내역 (v1 → v2)

| # | v1 | v2 | 코드·실험 영향 |
|---|---|---|---|
| 1 | 가시성 v 하나 | **존재 e(잠재)·관측 가능성 o·SAM 가시성 v 세 변수** 분리; 모델은 v와 o만 다룸 | 56 채널 정의 |
| 2 | 놀람 = Bernoulli + Gaussian(크기) | **MVE는 Bernoulli(가시성)만**. 크기 NLL은 정의에서 제거(크기 성분 미구현과 일치) | 57 손실 |
| 3 | 전이 유형별 z-정규화 | 정규화 3종 ablation(raw / 전역 CN / 전이별) + 희귀 전이 보호 규칙 | 57 `--norm` |
| 4 | 사건 = 1→0, 0→1 | **4 상태**: unexplained disappearance / unexplained appearance / failure-to-reappear(0→0, 설명 해제 후) / unresolved absence(검열) + **위반 시각 vs 확인 시각** 분리 | 57 사건 추출, 58 지연 열 |
| 5 | h에 영상 평균 q·c_trk 평균 | **미래 누설 제거**: 모든 h는 ≤t의 누적량. 문제 정의를 **오프라인 1단계 회고 추론**으로 확정(입력은 t+1 프레임의 픽셀 사용 가능, 대상 물체의 t+1 마스크·그 이후는 불가) | 56 특징표 |
| 6 | 모델 비교 로지스틱/GRU/f=0 | **6종**: 상수 / Markov / 이력만 / 설명만 / 이력+설명(MATTER-S) / GRU(선택) + **지도 시계열 분류기**(같은 특징, P 창 라벨) | 57 `--model` |
| 7 | FP/영상 0.1 = FPR 10% | **분리**: 사건 오탐률(FP/video, CN)과 영상 단위 FPR(영상 점수 τ_v). τ_e·τ_v 둘 | 58 |
| 8 | 손 영역 사건을 물체 열에서 제외 | **분모 유지**, 손 영역은 별도 region-level 행 | 58 |
| 9 | 우연 7.4%(셔플) | **두 우연**: 셔플(사전등록) + **해석적 우연**(영상 길이·사건 수·허용폭 기반) | 58 |
| 10 | P-H 50+50, 중복 20 | **100 고유 + 20 중복 = 120회**; 사건 단위 일치도 정의 | 검증지 |
| 11 | 주장 7곳 과잉 | 수정(§10, §11) | 논문 |
| 12 | "최초" 주장 | "to our knowledge" + 조사 범위 명시 | 논문 |
| 13 | References | PhysicsLENS 원문 재확인 반영; 미확인 항목 표시 | — |

추가된 P0 실험: E-C0(CN 전이 분포), E-C5(지도 시계열 분류기 대조), E-C6(정규화 ablation). 제거·추가 아이디어 없음.

---

## 1. Executive Summary (v2)

연구 질문은 v1과 같다. 수식은 **SAM 가시성의 오프라인 1단계 조건부 우도**로 고정했고, MVE는 가시성 전이만 모델링한다(~30 파라미터). 사건은 네 상태로 정의하며, "가림이 풀린 뒤 안 돌아옴"을 **failure-to-reappear**로 명시적으로 검출한다(그 시각이 "확인 시각", 가림 시작이 "위반 가능 시각"). 핵심 novelty 입증 조건은 **설명 변수가 있는 모델이 Markov·이력만·지도 분류기보다 사건 단위 지표에서 낫다**는 것(E-C3·C5). 주 지표는 **공동(물체+시점) 사건 AP와 R@0.1FP/video**이며 시점만 적중률은 보조다.

---

## 2. Mathematical Formulation (코드와 1:1)

### 2.1 세 변수
For object $k$ and geometry frame $t\in\{1..T\}$ (8 fps):
- $e_{k,t}\in\{0,1\}$: **true existence** in the scene — latent, never observed; the quantity the conservation assumption is about ($e$ constant over the clip).
- $o_{k,t}\in\{0,1\}$: **observability** — whether the object *could* be seen if it existed: not occluded by a surface in front, inside the frame, depth valid. Estimated from explanations $z$ (below); $o$ is itself an estimate.
- $v_{k,t}\in\{0,1\}$: **SAM visibility** — a mask of area $\ge a_{\min}$ (=`min_object_area`) exists for track $k$ at $t$. What we actually observe.

Consistency: $v=1 \Rightarrow e=1$ (a visible object exists; tracking false positives aside). $e=1,\,o=1 \Rightarrow v=1$ is the **permanence expectation**. $v=0$ with $o=0$ is uninformative; $v=0$ with $o=1$ after $v=1$ is evidence against $e=1$ (or a tracker miss).

### 2.2 문제 설정: 오프라인 1단계 회고 추론
At test time the whole clip is available. We ask, for each step $t\to t+1$: *given everything observable up to frame $t{+}1$ except track $k$'s own segmentation at $t{+}1$ and anything later, how surprising is $v_{k,t+1}$?* Inputs may therefore use frame $t{+}1$ pixels (RAFT flow $t\to t{+}1$, other objects' masks and depth at $t{+}1$) — these are the explanations an annotator also sees — but never $v_{k,t+1}$, $k$'s mask at $t{+}1$, or frames $>t{+}1$. This is retrospective (not causal forecasting); we state it as such.

### 2.3 정상 역학 모델 (MVE)
$$p_\theta\!\left(v_{k,t+1}=1 \,\middle|\, h_{k,t},\, z_{k,t\to t+1}\right)=\sigma\!\big(\theta^\top[h_{k,t};\,z_{k,t\to t+1};\,h\otimes z_{\text{sel}}]\big)$$
- $h_{k,t}$ (history, all from $\le t$): $v_{k,t}$; visibility run length $\ell^{1}_{k,t}$ (s) if $v_{k,t}=1$ else absence run length $\ell^{0}_{k,t}$; time since last visible; running mean of $\log q$ over visible frames $\le t$; running mean of tracker confidence $\le t$; last apparent size $\log q_{k,t^-}$ (last visible frame $\le t$).
- $z_{k,t\to t+1}$ (explanations at the propagated last location $\hat{x}_{k,t+1}$): 3D occlusion score (fraction of $\hat{x}$ covered at $t{+}1$ by another mask whose median depth is nearer by $>$ margin **and** whose flow $t\to t{+}1$ points into $\hat{x}$); 2D overlap (any mask); hand overlap; border distance of $\hat{x}$ and outward flow; region flow magnitude; camera scale change; stream present; re-segmentation score for the current gap (if run); observability $o$ (depth valid & $\hat x$ inside frame).
- $h\otimes z_{\text{sel}}$: two interactions only, $v_t\cdot\text{occ3d}$ and $(1-v_t)\cdot\text{occ3d}$ (so the model can learn "stay hidden while occluded" and "return when released").
- Trained on **CN train only**, maximizing $\sum\log p_\theta$ over all steps with $o$ known; class imbalance (1→1, 0→0 dominate) is handled by **per-transition-type reweighting to equal mass** (E-C0 measures the distribution first) and reported with and without.

**Surprise** $s_{k,t}=-\log p_\theta(v_{k,t+1}\mid\cdot)$. Size NLL is **not** used in MVE (apparent size enters only through $h$).

### 2.4 정규화 (E-C6 ablation; 기본 = 전역 CN)
- raw: $s$ as is.
- global-CN: $\tilde s=(s-\mu_{CN})/\sigma_{CN}$ over all CN steps.
- transition-specific: $\tilde s$ standardized within the observed transition type $(v_t,v_{t+1})$. **Risk**: rare types (1→0 under $o=1$) get standardized against few CN samples and the discriminative gap can be normalized away. Guard: if a type has $<200$ CN steps, fall back to global-CN for that type. Default = global-CN; the ablation reports all three.

### 2.5 사건 정의 (4 상태) — 위반 시각 vs 확인 시각
Let $r_t=\hat o_{t}$ be the explanation-based observability estimate ($\hat o=1$ iff occ3d $<\tau_o$ and inside frame and depth valid; $\tau_o$ fixed at 0.3 from v2geo, not tuned).

| State | Condition on track $k$ | Violation time $t_v$ | Confirmation time $t_c$ | Score |
|---|---|---|---|---|
| **Unexplained disappearance (UD)** | $v_t=1,\,v_{t+1}=0,\,\hat o_{t+1}=1$ | $t$ | $t$ | $\tilde s_t$ |
| **Unexplained appearance (UA)** | $v_t=0,\,v_{t+1}=1$, $\hat o_t=1$, and the pre-appearance re-segmentation at the first box found nothing (score $<\tau_r$) and the location is not at the border | $t{+}1$ | $t{+}1$ | $\tilde s_t$ |
| **Failure to reappear (FR)** | $v=0$ for a run starting at $t_0$ with $\hat o_{t_0+1}=0$ (explained start); later $\hat o$ becomes 1 at $t_1$ and $v$ stays 0 for $\ge W_r$ (0.5 s) | $\in[t_0,\,t_1]$ (unknown; reported as $t_0$) | $t_1{+}W_r$ | $\sum_{j=t_1}^{t_1+W_r}\tilde s_j$ |
| **Unresolved absence (XA)** | $v=0$ run with $\hat o=0$ until the clip ends, or $\hat x$ outside the frame until the end | — | — | none (censored; counted in coverage table) |

Rules for track boundaries: a track that **starts at frame 1** has no appearance; a track that **starts later** is a UA candidate only after the UA checks; a track that **ends at the last frame** has no disappearance (censored). Re-entry after frame exit: if DINOv2 re-linking joined it, the gap is explained (border); if a new track starts at the border, its start is explained (no UA).

**Events** = UD, UA, FR candidates with score above $\tau_e$ after per-object NMS (0.5 s). Each event carries $(k,\text{kind},t_v,t_c,\tilde s,m,z_{t})$ with magnitude $m=q_{k,t^-}\cdot(\text{frames gone}/\text{fps})$ (apparent-size × seconds; a proxy, not mass).

### 2.6 "놀람 ≠ 위반"의 구분 (정의로 고정)
Surprise detects *any* departure from the CN visibility dynamics given explanations. We attribute it to a permanence violation only through the **event checks** (2.5), the **control conditions** (CN false-event rate; HN comparison) and the **ablations** (explanations removed). Tracker misses with $\hat o=1$ remain a confound; the re-segmentation score and (P1) patch similarity are the only guards, and their failure rate is reported on CN as false events per video.

### 2.7 결측·관측 가능성 처리
| 양 | 결측 상황 | 처리 |
|---|---|---|
| $q$ | $v=0$ | 미정의; $h$에는 마지막 가시 $\log q$만 |
| depth at $\hat x$ | MoGe valid mask 0, 또는 기하 프레임 간격 > max_gap | $o$ depth-valid 비트 0; occ3d 결측 → 2D overlap만 사용하고 `occ_mode=2d` 비트 1 |
| flow | 기하 프레임 간 흐름 없음(끝 프레임) | 마지막 유효 흐름 재사용 + 결측 비트 |
| re-segmentation | 예산(24) 초과로 미실행 | 점수 NaN → 0.5 + 미실행 비트 |
| 손 마스크 | 손 트랙 없음 | 겹침 0 + 비트 |
모든 결측은 **값 + 지시 비트** 쌍으로 입력(모델이 결측을 학습). 모델 학습·평가에서 $o$가 알 수 없는 스텝은 제외하지 않고 비트로 둔다.

---

## 3. 특징표 (누설 점검)

| Feature | Physical meaning | Input time | Target | Uses future? | Missing |
|---|---|---|---|---|---|
| $v_t$ | SAM mask present | $t$ | $v_{t+1}$ | no | — |
| $\ell^1_t,\ell^0_t$ | run lengths | $\le t$ | | no | — |
| time since last visible | | $\le t$ | | no | ∞→cap 5 s |
| running mean $\log q$, c_trk | | $\le t$ | | **no (v1 used clip mean → removed)** | first frame: own value |
| last $\log q$ | apparent size | $\le t$ | | no | NaN→bit |
| occ3d | surface in front arriving | masks/depth at $t{+}1$, flow $t\!\to\!t{+}1$ | | pixels of $t{+}1$ only; **not** $k$'s mask at $t{+}1$ | bit |
| 2D overlap, hand overlap | | $t{+}1$ (others' masks) | | same | bit |
| border dist., outward flow | frame exit | $\hat x_{t+1}$, flow $t\!\to\!t{+}1$ | | same | — |
| region flow magnitude | motion | flow $t\!\to\!t{+}1$ | | same | bit |
| camera scale | global depth change | $t\!\to\!t{+}1$ | | same | bit |
| stream present | pouring | $t{+}1$ (stream track) | | same | — |
| re-seg score (gap) | SAM finds object in crop | frames of the gap window **after** $t$ (up to $t{+}1$ s) | | **yes, within the gap window** — allowed under retrospective setting; **excluded** in the "strict" ablation | bit |
| $\hat x_{t+1}$ | propagated last location | flow chain | | $t{+}1$ pixels | — |

Decision: retrospective one-step; the only feature looking beyond $t{+}1$ is the re-segmentation score (window up to 1 s). E-C2 includes a **strict** variant without it.

Fold independence (장면 5겹): per fold compute CN normalization $\mu,\sigma$, $\theta$, $\tau_e,\tau_v$, calibrator, vocabulary (if used) from the fold-train only; log fold id and the hash of each artifact in `results/cv_<fold>.json`. Test: single frozen set from train+val.

---

## 4. 모델 비교 (E-C0, E-C3, E-C5) — novelty 입증 조건

E-C0 먼저: CN train의 전이 분포 $(v_t,v_{t+1})\times\hat o$ 를 센다(예상: 1→1, 0→0이 95% 이상). 결과를 Tab A1에.

| 모델 | 입력 | 파라미터 | 학습 데이터 |
|---|---|---|---|
| Constant | $p=\bar v$ | 1 | CN |
| Markov | $p(v_{t+1}\mid v_t)$ | 2 | CN |
| History-only | $h$ | ~8 | CN |
| Explanation-only | $z$ | ~12 | CN |
| **MATTER-S** | $h,z$, 2 interactions | ~22 | CN |
| GRU (optional) | $h,z$ sequence | ~2k | CN |
| **Supervised temporal classifier (control)** | same $[h,z]$ per step | ~22 | **P windows (±0.5 s) = 1, CN = 0**, logistic; scene-CV |
| v1b rules / rules+2 fixes | — | 0 | — |

Reported per model: total NLL, **NLL per transition type**, calibration (reliability bins, ECE on CN val), and the event metrics of §6. **Novelty condition**: MATTER-S beats Markov and History-only on joint AP and R@0.1FP, with CI lower bound > 0; and is not worse than the supervised classifier (if the supervised control is better, the paper says so and attributes gains to the features, not to normal-dynamics learning).

---

## 5. Object proposals and tracking (raw 재사용 시 확인 사항)

| 문제 | 처리 (코드) | 보고 |
|---|---|---|
| 트랙 시작 전 가시성 | $v=0$ for $t<$ start; UA 후보는 start에서만 | — |
| 영상 시작부터 있던 물체의 첫 검출 | start = frame 1 → UA 아님; start ≤ 0.25 s도 UA 아님(초기화 지연) | 초기화 지연 수 |
| 진짜 등장 vs 추적 초기화 | UA 조건: pre-appearance re-seg score $<\tau_r$(=0.5, 고정) & 경계 아님 & $\hat o_t=1$; (P1) 패치 유사도 | UA 후보 중 조건별 탈락 수 |
| 같은 명사 다른 물체 병합 위험 | 병합 조건: 같은 명사 **and** 공유 프레임 ≥3 **and** IoU 중앙값 ≥0.5(겹침이 크고 지속). 나란한 두 접시는 IoU가 낮아 안 합쳐짐; 겹쳐 쌓인 두 물체는 합쳐질 수 있음 → 한계 | 병합 수, CN/P |
| 손 영역 정체성 | 명사 없음 → region-level 행에서만 | — |
| 화면 밖 → 재등장 | DINO 재연결(≤1 s)이면 같은 트랙, 간격은 border로 설명; 아니면 새 트랙, 경계 시작 → UA 아님 | — |
| 트랙 종료 vs 소멸 | 마지막 프레임 종료 = 검열(XA); 그 외 UD 후보 | XA 수 |
| V2 검출 가능성(raw) | recheck 'appear' 점수가 raw에 있음(예산 24 내) → 가능; 예산 초과 트랙은 결측 비트 | 재분할 미실행 비율 |

---

## 6. Evaluation Protocol (정의 고정)

### 6.1 두 임계값
- $\tau_e$ (event): CN val에서 **사건 오탐률 FP/video = 0.1**이 되는 $\tilde s$ 값(영상당 평균 사건 수). 사건 정밀도·재현율·FP/video에 사용.
- $\tau_v$ (video): 영상 점수 $S_v=\max_k\max_t \tilde s$ 에 대해 CN val **영상 단위 FPR = 10%**가 되는 값. J·FPR 고정 검출률에 사용.
- AUROC·AP는 임계값 없음.

### 6.2 사건 단위 지표 (test P with time; 예측 후보는 **$\tau_e$ 적용 전 전체 후보**를 점수순으로)
- **Joint object–temporal AP (primary)**: a prediction matches a GT event iff $|t_c-t_{GT}|\le0.5$ s (or tIoU ≥0.5 for interval GT) **and** noun matches (exact; synonym variant reported). One-to-one Hungarian per video; precision–recall over all predictions ranked by $\tilde s$; AP = area. Unmatched predictions in **P videos are "unverified"**, counted as FP in AP (standard) but also reported separately, because expert annotation is not exhaustive (1.8 sentences/video). The clean estimate of false events is on CN (6.4).
- **Joint R@0.1FP/video (primary)**: recall of GT events by predictions with $\tilde s\ge\tau_e$.
- **Temporal-only hit rate (secondary, 사전등록 B)**: per video, top event's $t_c$ within ±0.5 s / ±1.0 s of any GT time; also by $t_v$ (violation time) for FR events → "delay" column.
- **Object matching (secondary)**: among temporally matched events, noun exact / synonym.
- **Candidate coverage**: GT event whose object has a candidate region (track with matching noun, or hand region) — exact/synonym; **region-level coverage** includes hand regions.
- **Conditional accuracy (B′)**: hit rate on videos where the method emits ≥1 event, with the count.
- **Region-level row**: hand-region events scored on temporal hit only, denominator = all GT events (not reduced).
- **Chance**: (i) shuffle (사전등록): times permuted across videos; (ii) analytic: per video $c=\min(1,\,|\bigcup_i [t_i\pm0.5]|/D)$ for duration $D$ and GT times $t_i$; chance hit = mean $c$; for joint metrics, analytic chance for the object = frequency of the GT noun among candidate nouns. Both reported. (7.4% was shuffle-based on val RAVE.)

### 6.3 Baselines (same protocol)
chance ×2, constant time, raw tracker ends (no checks), v1b rules, rules+2 fixes (tools judged, reappearance check), M0 sliding window (temporal rows only), supervised temporal classifier (all rows), global VAD (P1). All use their own candidate set; M0-sw has no objects.

### 6.4 Negatives
FP/video on CN test and on HN test at $\tau_e$; distribution (0,1,2+). HN rate is reported but interpreted with its label definition (other glitches present).

### 6.5 Video-level (context)
E1–E4 AUROC·AP; J at $\tau_v$; within-scene pairwise accuracy & AUROC; detection rate at FPR 10%; Cohen's d. Generator-ID classifier AUROC as confound row (PhysicsLENS reports generator identity reaching AUC 0.72 on its own task [V] — the same confound).

### 6.6 Statistics
Scene bootstrap 2,000, 95% CI; paired differences vs each baseline; seeds 3 for learned parts. val numbers = design; test = confirmation, once.

### 6.7 P-H (label validation, not model validation)
- 100 **unique** train+val P videos with time (stratified by pattern/material), + 20 of them rated by both → **120 ratings** (혜진 60, 자연 60).
- Annotators list **all** permanence events (noun, time, kind) blind to model outputs.
- Agreement: video-level κ (any event / none); **event-level**: match annotator A's events to B's by ±0.5 s and noun → precision/recall/F1 between annotators, and kind agreement on matched pairs.
- Use: estimates label noise of expert statements on the dev set (how many expert events are confirmed; how many extra events exist → informs "unverified" rate). It does **not** replace test; test performance is scored against expert labels only, and the P-H noise estimate is reported next to it.

---

## 7. Experiments (P0 only + controls)

| ID | 가설 | 내용 | 비용 | 위치 |
|---|---|---|---|---|
| E-A1/A2 | H5 | 실패 해부 (있음) | 0 | Results §1 |
| E-B1 | H1 | 커버율: 캡션 / +도구 / +손 영역(region-level) | CPU | Tab 2 |
| **E-C0** | — | CN 전이 분포 | CPU | App |
| **E-C1** | H2 | 사건 지표(§6.2) MATTER-S vs 기준선 | CPU | Tab 3 |
| **E-C2** | H3 | 설명 절제: z 전체 / 없음 / 2D만 / 3D만 / strict(재분할 제외) | CPU | Tab 4 |
| **E-C3** | novelty | 모델 6종 + 전이별 NLL + ECE | CPU | Tab 4 |
| **E-C5** | novelty | 지도 시계열 분류기(같은 특징) | CPU | Tab 4 |
| **E-C6** | — | 정규화 3종 | CPU | App |
| E-D1/D2 | H4 | 영상 단위 맥락 + 생성기 교란 | CPU | Tab 5 |
| E-F1 | — | P-H 120 ratings | 사람 | Results §3 한 행 |
| E-T | — | test 1회 | CPU | 전체 |
P1: 어휘(E-E1), DINO 채널·전역 VAD(E-G1). P2: 재추적, 앙상블, 심각도, Qwen.

MVE = E-B1 + E-C0 + E-C1 (+C3 핵심 3행). 게이트(§8.4 v1) 유지하되 G1 분모·기준을 region-level 커버율과 object-level 커버율 둘로 보고.

---

## 8. Page budget (CVPR, 8 pages max incl. figures, refs excluded)

| Section | Pages | 필수 표·그림 |
|---|---|---|
| Abstract + Intro | 1.25 | Fig 1 |
| Related Work | 0.5 | — |
| Problem & Method | 1.75 | Fig 2 |
| Setup | 0.75 | Tab 1 |
| Results §1 failure anatomy | 0.75 | Fig 3 |
| Results §2–3 coverage, events | 1.5 | Tab 2 (compact), Tab 3, Fig 4 |
| Results §4 ablations | 0.5 | Tab 4 (compact) |
| Results §5 video-level | 0.5 | Tab 5 |
| Limitations + Conclusion | 0.5 | — |
| **Total** | **8.0** | |
부록으로: E-C0 분포, 정규화 ablation, 보류 사유 상세, 생성기 분포, 동의어표, P-H 상세, 개발 결과(v1/v1b/v2geo), 실행 명령, 특징표(§3).

---

## 9. Paper text (English, placeholders)

### Title
**MATTER: Localizing Object-Permanence Violations in Generated Video with Explanation-Conditioned Surprise**

### Abstract
Video generators routinely violate object permanence: a fork disappears under a hand, a second bowl appears. Evaluators that score a whole clip cannot say which object broke the rule or when, and on Physion-Eval the best multimodal critics reach a Youden's J of 9.8% on egocentric videos. We first examine where this failure comes from on Physion-Eval: a caption-only model is as accurate as a fine-tuned VideoMAE for video-level detection on our validation split (AUROC [0.74] vs [0.65]), both collapse when positives and negatives share a source scene, and 63% of the objects experts describe as vanishing or appearing are not named in the generation prompt, with hand-held objects three times more frequent among violations than among other glitches. We therefore localize instead of classify. MATTER tracks every object candidate, records at each frame the explanations a physically consistent video would offer for a change of visibility — occlusion by a nearer surface, exit through the frame border, camera motion — and learns, from clean generated videos only, the probability that an object is visible at the next frame given its history and these explanations. The negative log-likelihood of what is then observed is an object-level, explanation-conditioned surprise; its peaks, after four explicit checks, are events with an object, a violation time, a confirmation time and the recorded explanation. Using Physion-Eval's 0.1 s expert timestamps we define an event-level protocol (joint object–time AP, recall at 0.1 false events per clean video) and compare against chance, the raw tracker, rule-based verification, a sliding-window classifier and a supervised classifier on the same features. MATTER reaches a joint AP of [TBD] and a temporal hit rate of [TBD]% (chance [TBD]%, rules 4.8%), at [TBD] false events per clean video; removing the 3D occlusion explanation lowers AP to [TBD]. Code, protocol and failure anatomy are released.

### Introduction
(P1) Recent video generators are described as world simulators, yet experts find physically observable glitches in 83% of third-person and 94% of egocentric Physion-Eval videos [Zhang 2026]. Among the most elementary is a violation of object permanence: a fork held in a hand is gone two frames later, or a bowl appears where there was none (Fig. 1).

(P2) Finding such violations matters beyond benchmarking. If generated video is to serve as a simulator or as training data for embodied agents, one needs to know not only *that* a clip is implausible but *which object* broke *which expectation* and *when* — the information a human reviewer points to.

(P3) Existing evaluators do not provide it. Video-level judges, whether multimodal language models [Zhang 2026], learned scorers [PhyProbe; VideoCon-Physics] or trajectory statistics of frozen features [GeoPhys], return one number per clip. On Physion-Eval the strongest critic, Gemini 3.0 Pro, misses 90.1% of egocentric glitch videos [Zhang 2026]. On synthetic violation-of-expectation benchmarks, single frozen backbones reach AUROC 0.57–0.61 [Internò 2026] and a linear probe on V-JEPA 2 features 0.58 [jepa-surprise], and prediction-error "surprise" does not peak where the violation is [localized VoE]. On our split a caption-only classifier matches a fine-tuned VideoMAE (Sec. 5.5).

(P4) Two gaps remain. First, no reported method localizes permanence violations in generated video to an object and a time, and no protocol scores that; Physion-Eval provides 0.1 s timestamps but evaluates localization only qualitatively, and PhysicsLENS emits time windows but does not score them [PhysicsLENS]. Second, the distinction that makes a disappearance a violation — that it is *not* explained by occlusion, frame exit or camera motion — is either supplied by a renderer (PLATO, ADEPT) or absent (V-JEPA, GeoPhys).

(P5) We argue the problem is object-level and local. In Physion-Eval the violation concerns one object for a fraction of a second; global pooling suppresses exactly such patch-level temporal cues [Cui 2026]. Our own measurement-based verifier, which tracked caption nouns and applied hand-set rules, held 57% of its disappearance candidates in violating videos under a 2D occlusion rule and found that 63% of experts' objects were never tracked (Sec. 5.1).

(P6) We therefore model the *normal dynamics of visibility conditioned on explanations*, learned from clean generated videos only, and score the observed visibility of each object by its negative log-likelihood — the violation-of-expectation idea of PLATO and V-JEPA, but at the object level and with explicit explanations as conditioning variables rather than as rendered ground truth.

(P7) MATTER (Fig. 2) runs frozen perception (SAM 3.1, DINOv2, MoGe-3, RAFT), builds for each object a per-frame record of visibility, apparent size and explanations, learns a ~20-parameter conditional model on clean videos, and extracts events of four kinds — unexplained disappearance, unexplained appearance, failure to reappear, and unresolved absence — each with an object, a violation time, a confirmation time and its explanation record.

(P8) Contributions. (i) An object-level, explanation-conditioned surprise for object permanence in generated video, learned from clean videos only, with events that name the object and the moment. (ii) An event-level evaluation protocol on Physion-Eval timestamps — joint object–time AP and recall at a fixed false-event rate — with baselines including a supervised classifier on the same features; to our knowledge no prior work reports object-and-time localization of physics violations on Physion-Eval, VideoPhy or IntPhys-style data. (iii) An anatomy of permanence failures in Physion-Eval: objects outside the prompt, hand–object interaction, the cost of 2D occlusion rules, and a blind spot (identity transformation) of both the label taxonomy and mask-based detection.

### Problem Formulation (논문 §3) → §2.1–2.5 수식 그대로 (e, o, v; retrospective one-step; $p_\theta$; surprise; four events).

### Method paragraph (논문 §4)
*Perception.* SAM 3.1 tracks the caption nouns and a fixed list of hand and tool prompts at 8 fps; DINOv2 re-links tracks of the same noun across gaps ≤1 s; MoGe-3 gives per-frame relative depth and RAFT the flow between geometry frames. Tool tracks (knife, sponge, …) are judged like any object; hand, faucet and stream tracks serve only as explanations. Duplicate tracks of one object (same noun, median mask IoU ≥0.5 over ≥3 shared frames) are merged. *State and explanations.* For each track we record $v_t$, apparent size $q_t=a_t d_t^2$, and the explanation vector $z_{t\to t+1}$ at the last location propagated by flow (Sec. 3). *Normal dynamics.* A logistic model with ~20 parameters is fit on clean training videos to predict $v_{t+1}$ from history and explanations, with transition types reweighted to equal mass. *Surprise and events.* $\tilde s_t$ is the CN-standardized negative log-likelihood; events are UD/UA/FR candidates above $\tau_e$ after per-object non-maximum suppression, with FR scored over the 0.5 s after the explanation is released. *Video score.* $\max\tilde s$; an optional calibrator (5 parameters) on event statistics is trained with positive labels and reported separately.

### Experimental Setup paragraph
*Data.* Physion-Eval [Zhang 2026]: 9,569 generated videos from Sora 2, Veo 3.1 Fast, Kling 2.5, Hailuo 2.3 and Wan 2.2, each generated from the first frame and caption of a real source video; the released benchmark lists 12,718 videos, the difference being [TBD: real clips / withheld items]. Labels: P (expert statement describes a conservation violation; LLM-extracted, 71.9% agreement with human audit on 32 confident sentences), HN (glitch present, no conservation statement), CN (no glitch). Splits by source scene: train/val/test P 1,268/182/355, HN 395/48/159, CN 581/67/176. Expert timestamps (0.1 s) give [TBD] events in test P. *Use of expert labels.* The verifier of our earlier version used expert text only for scoring; MATTER v2 additionally uses expert time windows to train the supervised control and the optional calibrator, and expert nouns only for synonym matching; the surprise model never sees them. Inference inputs are the video and its caption. *Baselines, metrics, statistics*: Sec. 6. *Compute*: perception 116 s/video on one GPU (cached); all learning in this paper runs on CPU in minutes.

### Captions
- **Fig. 1.** A permanence violation is local. Top: frames of a Physion-Eval clip (Veo 3.1 Fast). Middle: SAM visibility $v$ of each tracked object and the explanations available at each frame (hand overlap, 3D occlusion, frame exit). Bottom: MATTER's explanation-conditioned surprise for the bowl; the expert marked [2.6] s. The clip's video-level score from a fine-tuned VideoMAE is [TBD].
- **Fig. 2.** Observe → Explain → Surprise. Per object and frame, visibility and apparent size are observed; explanations are computed at the propagated last location; a model of normal visibility dynamics fit on clean videos yields the surprise of what is observed; four event checks turn peaks into events with object, times and explanation record.
- **Fig. 3.** Where generators fail (train+val). (a) Of 815 expert vanish/appear events, 37% concern an object named in the caption. (b) Expert sentences of P vs HN videos: hand-held objects are 3× enriched (13.9% vs 4.5%). (c) Of disappearance candidates held by the earlier rule-based verifier, 57% (P) and 51% (CN) were held for occlusion.
- **Tab. 3.** Event-level results on Physion-Eval test. Joint AP and R@0.1FP match object noun and time (±0.5 s, tIoU≥0.5 for intervals); temporal hit uses the top event only; FP/video on CN and HN at $\tau_e$ fixed on validation. Scene-bootstrap 95% CIs. The sliding-window classifier predicts time only; hand-region events are scored in the region-level row.

---

## 10. Claim–Evidence Matrix (수정)

| ID | Claim (paper wording) | Evidence | Exp | Status | Fallback |
|---|---|---|---|---|---|
| CL1 | On our validation split a caption-only classifier matches a fine-tuned VideoMAE, and both lose their margin within a source scene. | 0.739 vs 0.654; within-scene 0.52 | E-D1 | val 입증 → test | — |
| CL2 | 63% of expert vanish/appear objects are not named in the generation prompt; hand-held objects are 3× enriched in P over HN. | 52, 55 | E-A1 | 입증 | — |
| CL3 | Our earlier 2D occlusion rule held 57% of disappearance candidates in P (51% in CN). | 48 | E-A2 | 입증 (후보 보류율; GT 제거율 아님) | — |
| CL4 | Judging tool tracks and adding a hand region raise object-level coverage from 37% to [TBD] (region-level [TBD]). | — | E-B1 | 예정 | "coverage remains binding" |
| CL5 | MATTER-S attains joint AP [TBD] / R@0.1FP [TBD], above chance, the raw tracker, rules and the sliding-window classifier (CI>0). | — | E-C1 | 예정(핵심) | 부정 결과 보고 |
| CL5b | …and not below a supervised classifier on the same features. | — | E-C5 | 예정 | "gains come from the features" |
| CL6 | Removing the 3D occlusion explanation lowers joint AP by [TBD]. | — | E-C2 | 예정 | — |
| CL7 | The surprise model is trained on clean videos only (~20 parameters); the optional calibrator and the supervised control use positive labels. | 설계 | — | 사실 | — |
| CL8 | Identity transformation is described in 5% of P and more often in HN; neither the taxonomy nor mask-based detection treats it. | 55 | — | 관찰 | — |
| CL9 | To our knowledge, no prior work reports object-and-time localization of permanence violations on Physion-Eval/VideoPhy/IntPhys-type data. | 조사 §4 v1 | — | 문헌 (hedged) | 삭제 |

과잉 해석 수정 목록: J 9.8% ≠ 90% 미검출(90.1%는 Gemini 3.0 Pro의 미검출률로 따로 인용); "invented props" → "not named in the prompt (the source first frame is real, so many are present from the start)"; "all video models shortcut-dominated" → "on this split a caption-only model matches…"; 57% = 후보 보류율; $q$ = apparent size proxy; CN-only 주장은 surprise 모델에 한정; "first" → "to our knowledge".

---

## 11. References (대조 결과)

[V] 확인: 1 Physion-Eval 2603.19607 (J 19.1/9.8; Gemini 3.0 Pro 74.4/90.1% miss; 12,718 videos; 1,734+752 real; fields). 2 V-JEPA intuitive physics 2502.11831 (Garrido et al., 2025). 3 V-JEPA 2 2506.09985; V-JEPA 2.1 2603.14482. 4 Localized VoE 2611.18979. 5 jepa-surprise 2611.01815 (V-JEPA2-G 0.579 scene-CV). 6 GeoPhys 2606.20707 (Internò et al.; LikePhys OR 98.3; IntPhys2 single 58.8–61.7; AUROC 57–61). 7 ReStraV 2507.00583 (NeurIPS 2025). 8 Readout 2607.15321 (Cui et al., NeurIPS 2026). 9 **PhysicsLENS 2610.01162 — 수정**: robotics I2V benchmark of "physical property blindness"; 439 videos, 4 generators; automated pipeline Screening/Localization/VLM/Reporting using frame differences, flow, DINOv2 change, point tracking incl. "points that vanish inside the frame"; outputs per-video reports with time windows but **localization is not evaluated**; AUC: plausibility 0.72, violation detection 0.73; generator identity 0.72. (v1의 "0.58→0.72"는 미확인 수치 → 삭제.) 10 PhyDetEx 2512.01843. 11 PhyProbe (NVIDIA page; pairwise 82.4, ρ 0.458, no temporal eval). 12 VidForensics-M1 2608.11201 (tIoU 0.7); VICA 2611.28485. 13 IntPhys 2 2506.09849. 14 Tracking Is Not Permanence 2610.07355.
[B] 재확인 필요: PLATO (Piloto 2022), ADEPT (Smith 2019), Liu 2018, Sultani 2018, Gururangan 2018, Geirhos 2020, IntPhys 2019, VideoPhy/VideoPhy-2, PVBench, VeriPhy, PIVOT, "hedra"(36%@10%FPR — **출처 확인 전 인용 금지**), SAM 3.1·DINOv2·MoGe-3·RAFT 원 논문(bib 기존).

---

## 12. Reproducibility (v1 §17 유지 + 추가)
- `results/freeze_1212.json`에 $\tau_e,\tau_v,\tau_o(0.3),\tau_r(0.5),W_r(0.5\,\text{s})$, 정규화 모드·통계, 전이 가중, 동의어표 해시, 모델 계수.
- `scripts/run_unseen.sh`: 04 → 56 → 57(동결 로드) → 사건 JSON(네 상태, $t_v,t_c,m,z$) + 카드.

---

## 13. 결정
핵심 문제 없음 → **설계 고정, 실험 착수**: 56(상태 시계열, §2–3 특징표 그대로) → E-C0 → 57 → E-B1/C1. 추가 아이디어 금지; 이 문서 밖의 변경은 사전등록 §23 추가 항목으로만.

---

## 14. Training Monitoring and Optimization Diagnostics (코드 확인 12/12 02:10)

### 14.1 학습 모듈 현황 (실제 코드 기준)

| 모듈 | 학습 데이터 | 목적함수 (최적화) | 공통 평가 loss | optimizer | 검증·선택 | 조기 종료 | 실제 기록되는 것 | 파일·함수 | 상태 |
|---|---|---|---|---|---|---|---|---|---|
| VideoMAE-B fine-tune (backbone+head) | train P/HN/CN (E3) 16프레임 | BCE-with-logits, pos_weight | 같은 BCE | AdamW, layer decay 0.75, warm-up 2ep, cosine, fp16, 15ep | val AUROC 최대 epoch → `save_pretrained(out_dir)` (best만, last 없음) | 없음(15ep 고정) | `<out_dir>_curve.csv`: epoch, train_loss, val_loss, val_auroc — **12/11 추가. 현재 E3 체크포인트는 그 전에 학습 → 원본 곡선 미기록(복원 불가)** | `matter/models/videomae.py:finetune` (116–152행), `scripts/09_train_videomae.py` | 구현됨(다음 학습부터), train AUROC·lr·grad norm 미기록 |
| 교차 특징(5 fold) | fold별 | 상동 | 상동 | 상동 | 상동 | — | 상동 | `09_train_videomae.py --fold`, `09b_crossfit_features.py` | 상동 |
| Fusion head M4 / M4-late / M0 head (VideoMAE 768 ⊕ MATTER 41) | train cf 특징 | **focal(γ)** 또는 bce(설정) | 곡선의 train/val loss는 **목적함수와 같은 함수**(focal이면 focal) — BCE 별도 기록 없음 | AdamW lr·wd(cfg), 50ep | val AUROC 최대 epoch state 보관, patience 조기 종료 | 있음 | `results/heads/<model>_<task>_<tag>_seed<k>_curve.csv`: epoch, train_loss, val_loss, train_auroc, val_auroc; `.pt`: state, mu/sd, best_epoch, val_auroc — **12/11 추가. 12/9 원본 헤드는 미저장·곡선 없음; 47의 곡선은 동일 설정 재학습본** | `matter/models/fusion.py:train_eval`, `scripts/10_train_fusion.py`, `47_train_vs_val.py` | 구현됨; BCE 공통 loss·Brier·AP·lr·grad norm·시간 미기록 |
| 48 RCA 보조 분류기(MATTER-only, concat, balanced, residual; 로지스틱·GBT) | train | sklearn 기본(L2 로지스틱 / GBT) | — | lbfgs / GBT | 없음(한 번 fit) | — | 결과 수치만(`rca_1211/summary.md`) | `48_rca.py:_heads` | **미저장, 곡선 없음** |
| 캡션 TF-IDF, 생성기-ID, 도메인 분류기 | train | 로지스틱 | — | lbfgs | 없음 | — | 수치만 | `48_rca.py:_shortcut`, `_shift` | 미저장 |
| M0 슬라이딩 윈도우 | — (추론만) | — | — | — | val 규칙 선택 | — | `results/m0_sw_rule.json`(계획) | `45_m0_sliding.py` | 학습 없음 |
| **Normal Dynamics (MATTER-S)** | CN train 스텝 | Bernoulli NLL, 전이별 가중 | 같은 NLL(가중 없는 값도) | lbfgs(로지스틱) | CN val NLL; fold별 | 수렴(lbfgs) | §14.2 전부 | `57_normal_dynamics.py`(미작성) | **미구현** |
| Markov / 이력만 / 설명만 / 상수 | CN train | 상동 | 상동 | 닫힌 해 / lbfgs | 상동 | — | 상동 | 57 | 미구현 |
| GRU (선택) | CN train | 상동 | 상동 | Adam, ≤100ep | CN val NLL, patience 10 | 있음 | 상동 + lr·grad norm | 57 | 미구현 |
| 지도 시계열 분류기(대조) | P 창=1/CN=0 | BCE(클래스 가중) | BCE | lbfgs | val AUROC(사건), fold | — | §14.2 | 57 `--supervised` | 미구현 |
| Event calibrator (선택) | 매칭 P 트랙 창 | BCE | BCE | lbfgs | fold | — | §14.2 | 57 `--calib` | 미구현 |
| 어휘 예측기 (P1) | train P 문장 | 다중라벨 BCE | 동일 | lbfgs | recall@3 fold | — | §14.2 | 59(미작성) | 미구현 |
| 새 fusion head (맥락) | cf 특징 + 사건 통계 | 기존 fusion.py 재사용 | focal/bce + **BCE 공통 열 추가 예정** | 상동 | 상동 | 상동 | 상동 | fusion.py 확장 | 수정 필요 |
| Gaussian size model | — | — | — | — | — | — | — | — | **사용 안 함(§0 #2)** |

### 14.2 Monitoring protocol (새 모듈 전부, 기존 모듈은 다음 학습부터)
공통 로거 `matter/trainlog.py`(미구현, 57·10·09에서 호출):
- epoch/iteration, `objective_train`(최적화 함수 그대로), `common_train`, `common_val`(**BCE 또는 NLL, 가중·정규화 없음**), 개별 손실 항(가중 전이별 NLL, 보정기 항), train/val AUROC·AP(계산 가능한 경우), Brier, ECE(10-bin), lr, grad norm(torch 모델), parameter L2 norm, wall time, best epoch·선택 기준값, early-stop epoch, seed, fold, `converged`(lbfgs: `n_iter_`, status; torch: 마지막 5ep 개선 < 1e-4).
- lbfgs 로지스틱: `sklearn` 대신 **직접 iteration 콜백**이 없으므로 `scipy.optimize.minimize(method="L-BFGS-B", callback=…)`로 목적함수를 매 반복 기록(모델·최적화 방식은 동일한 L2 로지스틱; 구조 변경 아님). 초기·최종 목적값, 반복 수, 수렴 플래그.
- Normal dynamics 전용 (A/B 분리):
  - **A. CN train/val 정상 예측**: NLL(가중/비가중), Brier, **전이별 NLL과 표본 수**(1→1, 1→0, 0→1, 0→0 × ô), reliability 곡선·ECE, 설명 변수별 단일 특징 NLL.
  - **B. P/HN/CN val 위반 검출**: 놀람 분포(CN/HN/P, 전이별), 사건 AP(joint), temporal hit, R@K, FP/video, 영상 AUROC/AP — **학습 종료 후 1회**(모델 선택엔 A만 사용; B로 고르면 CN-only 학습이라는 주장이 깨짐).
- 저장 형식: `results/training_logs/<exp_id>/fold_<k>/seed_<s>/{config.json, metrics.csv, summary.json, best_checkpoint.pt|.joblib, last_checkpoint.*, loss_curve.png, metrics_curve.png}`; fold·seed 집계 `results/training_logs/<exp_id>/aggregate.{csv,png}` (평균±표준편차, 일반화 간극 = common_train − common_val).
- 자동 그림: train vs val loss, train vs val AUROC/AP, 간극, 전이별 NLL 막대, reliability, fold·seed 분포(stripplot).
- test loss/AUROC는 학습 중 계산하지 않는다(코드가 `split=="test"`를 로거에 넘기면 예외).

### 14.3 진단 기준
| 현상 | 신호 | 조치 |
|---|---|---|
| Overfitting | common_val ↑ while common_train ↓; 간극 > 0.1 nat(NLL) 또는 AUROC 간극 > 0.15 | 파라미터 축소·정규화; 보고 |
| Underfitting | train·val 모두 상수 모델과 차이 < 0.01 nat | 특징 점검 |
| Optimization failure | lbfgs 미수렴, grad norm 폭주, NaN | lr/스케일 점검; 특징 표준화 |
| Distribution shift | CN val NLL ≫ CN train NLL이지만 간극이 fold 간 일정; P의 놀람 분포가 CN과 전이별로 어떻게 다른지 | HN 대조 |
| Class imbalance | 전이별 NLL 편차; 1→0 NLL이 가중 전후 크게 다름 | 가중 모드 보고 |
| Feature discriminability 부족 | 설명 변수별 단일 특징 NLL이 상수 모델과 같음; G3 | 시나리오 A |
| Shortcut | 장면 지름길 불가(임베딩 없음)지만 생성기별 놀람 분포 차이 확인 | 생성기 층별 보고 |
| Modality dominance (fusion) | grad×input 기여(48의 `_attrib`) | 보고 |
| Calibration failure | ECE > 0.05, reliability 기울기 ≠ 1 | 온도 보정(val)만 |
| Sanity | 50 스텝 소집합에서 train NLL → 0 근접(과적합 가능 확인); 라벨 셔플 시 AUROC ≈ 0.5 | 실행 전 1회 |

### 14.4 논문 반영
본문: Tab 4에 각 모델의 common_val NLL(전이별 1→0, 0→1 포함)과 사건 AP 나란히. 부록: 학습 곡선(VideoMAE 재학습본과 fusion 재학습본은 "re-run with identical settings"로 명시, 원본은 "not recorded"), reliability, fold·seed 분포, 전이 분포(E-C0).

---

## 15. Model Checkpointing and Reproducibility (코드 확인 12/12 02:10)

### 15.1 현황 표

| Model | Trainable params | Loss | Training log | Checkpoint path (실제) | Preprocessing state | Loading | Unseen inference | Status |
|---|---|---|---|---|---|---|---|---|
| VideoMAE-B backbone+head (E3) | ~87M, 전부 학습 | BCE+pos_weight | `<out>_curve.csv`(다음 학습부터) | `work/<proto>/videomae/<task>/` (HF `save_pretrained`, best만) + processor | processor 저장됨 | `extract_features(model_dir)`, 45 | 가능(09·45 경로) | 저장됨(확인: 경로 존재 여부는 서버에서 `ls`로 재확인 필요) |
| VideoMAE fold 모델 ×5 | 상동 | 상동 | 상동 | `videomae/<task>_fold<k>/` | 상동 | 09b | — | 상동 |
| Fusion heads M0/M4/M4-late (3 seeds) | 832→256→1 ≈ 214k (+41→64) | focal γ | `results/heads/*_curve.csv`(12/11+) | `results/heads/<model>_<task>_<tag>_seed<k>.pt` (state, mu, sd, hidden, proj, dropout, best_epoch, val_auroc) | mu/sd 포함; **feature 이름·순서·backbone 해시 미포함** | **로더 미구현**(torch.load 후 FusionHead 재구성 코드 없음) | 불가(로더 없음) | 저장 12/11+; 12/9 원본 미저장. 로더·메타 추가 필요 |
| 48 sklearn heads / TF-IDF / 생성기-ID | 수십~수천 | L2 로지스틱 | 없음 | **없음** | 없음 | 없음 | 불가 | 미저장(맥락 표용; 재실행으로 재현) |
| MATTER-S (normal dynamics) | ~22 | NLL | §14.2 | `results/training_logs/E-C3/fold_k/seed_s/best_checkpoint.joblib` + 최종 train+val 모델 `results/models/matter_s.joblib` | 특징 이름·순서, 결측 비트, CN μ/σ(정규화), 전이 가중, τ_e·τ_v·τ_o·τ_r·W_r | `matter/state_model.py:load()` | `run_unseen.sh` | 미구현 |
| Markov/이력/설명/상수/GRU | 1–2k | NLL | 상동 | 상동(exp_id별) | 상동 | 상동 | — | 미구현 |
| 지도 분류기 / calibrator / 어휘 | ~22 / 5 / 50×d | BCE | 상동 | 상동 | 상동 | 상동 | calibrator만 추론 경로 | 미구현 |
| 새 fusion head | 상동 fusion.py | focal/bce | 상동 | `results/heads/` + 메타 확장 | mu/sd + 이름·순서 + backbone sha | 로더 추가 | 가능해짐 | 수정 필요 |

### 15.2 Checkpoint 내용 (새 모듈 공통; fusion은 확장)
state_dict 또는 joblib estimator; architecture/config; `feature_names`(순서 고정), 입출력 차원; 정규화 통계; 결측 처리 규칙(비트 목록); 보정·임계값; best epoch/iteration·best val 값; history 경로; seed; fold; `split_hash`(train id 목록 sha256); backbone 체크포인트 경로+sha256; git commit; optimizer state(재개 필요 시만, 기본 저장 안 함).

### 15.3 Best vs last
torch 모듈(VideoMAE, fusion, GRU): best(val 기준)와 last 둘 다 저장(현재 VideoMAE·fusion은 best만 → last 추가). 논문 수치는 **best**로 생성하고 summary.json에 `used_checkpoint` 기록. CV: fold·seed별 저장; **test·unseen에 쓰는 최종 모델 = train+val 전체로 재학습한 단일 모델**(fold 앙상블 아님; CN 정규화·τ도 train+val에서 재추정) — 동결 파일에 명시.

### 15.4 Sanity check (`scripts/60_ckpt_roundtrip.py`, 미구현)
학습 → 저장 → 객체 삭제 → **별도 프로세스**(`subprocess`)에서 로드 → 같은 val 입력 추론 → 점수 `np.allclose(atol=1e-6)` 확인 → 학습에 안 쓴 dev 영상 1개로 `run_unseen.sh` end-to-end. fusion은 backbone sha·feature 순서·mu/sd 일치까지 검사. 결과를 `results/training_logs/<exp>/roundtrip.json`에.

### 15.5 동결 파일 `results/freeze_1212.json`
최종 체크포인트 경로+sha256(backbone, heads, MATTER-S, calibrator), 정규화·보정·임계값, 실험 설정(config sha), 평가 코드 git commit, split 해시. test 평가 후 모델·τ 변경 금지(44/58이 freeze 해시 불일치 시 거부).

### 15.6 구현 목록 (완료/필요)
- 완료: VideoMAE 곡선·best 저장(다음 학습), fusion 곡선·state 저장(12/11).
- 필요: `matter/trainlog.py`; fusion 로더(`FusionHead.load`)·메타 확장·last 저장; 57의 모든 모델 저장·로드; 60 roundtrip; freeze 작성·검증 훅; `run_unseen.sh`.
- 미확인(서버에서 확인): VideoMAE E3 체크포인트 실제 경로·존재, fold 체크포인트 존재, 47의 재학습 헤드: 코드 확인 결과 `save_path`를 넘기지 않음 → **곡선만 있고 가중치 미저장(확정)**. 10을 다시 돌려야 `.pt`가 생김.
