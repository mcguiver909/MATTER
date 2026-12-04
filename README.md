# MATTER — Auditing Material Conservation in Video Generation

SKKU Intelligent Vision 기말 프로젝트 코드 (강혜진, 박자연). 실험계획서 **v3.13** 구현.

MATTER는 생성 영상에서 물질 보존 위반을 찾습니다. 강체가 사라지거나 줄어드는 경우, 액체가 생기거나 없어지는 경우, 붓는데 수위가 그대로인 경우 등입니다. 판정은 학습하지 않고, 고정된(frozen) 인식 모델 출력 위에서 **질량수지 규칙**으로 합니다. 학습하는 부분은 하류 응용(VideoMAE + 융합 분류기) 하나뿐입니다.

```
video ─► frozen perception (SAM 3.1 · MoGe-3 · RAFT · DINOv2 · CLIP)
      ─► ① material-aware state  x_i(t) = [M, E, N, q, U]   (rigid q=a³, liquid q=h/H)
      ─► ② interaction relations e_ij=(i,j,k,t_s,t_e,c)  →  admissible change 𝒜=[l,u]
      ─► ③ residual r = max(l−Δ̃, 0, Δ̃−u) → V1–V6 events (object, time, pattern, Z, C) / Unknown
      ─► (downstream) 41-d f_MATTER + VideoMAE-B → fusion head F
```

## 저장소 구조

| 경로 | 내용 |
|---|---|
| `matter/data` | 메타데이터 색인, 원본 장면 id, 문장 규칙 라벨(P/P_out/HN/CN/U), 장면 단위 분할 |
| `matter/perception` | SAM 3.1 추적, MoGe-3 점지도, RAFT 광류, DINOv2/CLIP, 캡션→프롬프트·물질 |
| `matter/measure` | 강체 a³(RANSAC Umeyama + 배경 스케일 보정), 액체 h/H, 소멸·재등장 확인, **상호작용 검출** |
| `matter/engine` | 𝒜·잔차·V1–V6·Z·C, CN-train 보정, 규칙 사다리(R-agn→R-full), PVBench 기반 R-pvb |
| `matter/features.py` | f_MATTER 41차원, Raw-q 21차원, Raw-q⁺ 48차원 |
| `matter/models` | VideoMAE-B 미세조정·특징 추출, 융합 분류기 F (focal loss) |
| `matter/diagnostics.py` | 인식 오류 vs 물리 위반: 조작 시험, 사건 근거·원인 1차 분류 |
| `matter/pipeline.py` | 영상 1개 → 물체별 상태 시계열 (stage A: GPU 인식, stage B: CPU 측정) |
| `scripts/` | 번호순 실행 스크립트 |
| `tests/` | CPU 단위 테스트(합성 데이터) — `pytest` |

## 서버 준비

Linux 또는 WSL2가 필요합니다. MoGe-3가 Triton 기반 FlexGEMM에 의존하기 때문입니다. 테스트 기준 GPU는 RTX 3090 (24 GB)입니다.

```bash
git clone <this repo> && cd matter
bash env/setup.sh matter          # python 3.12, torch 2.10.0+cu128, sam3, MoGe (pinned commits)
conda activate matter
hf auth login                     # SAM 3.1은 gated 모델 (접근 승인 필요)
bash scripts/download_models.sh   # sam3.1, moge-3-vitl, dinov2-small, clip-b/32, videomae-base, RAFT
python scripts/00_check_env.py --set paths.videos=/data/videos paths.metadata=/data/meta/all_metadata_with_caption.json
```

- 모델 가중치는 git에 넣지 않습니다. Hugging Face와 torch 캐시에 내려받습니다.
- `sam3.use_fa3: false`가 기본입니다. FlashAttention-3는 Hopper GPU용이라 3090에서는 끕니다.
- 경로는 `configs/default.yaml`의 `paths.*`를 고치거나, 실행할 때마다 `--set paths.videos=...`로 넘기면 됩니다.

## 실행 순서 (계획서 §5.6)

```bash
S="--set paths.videos=/data/videos paths.metadata=/data/meta/all_metadata_with_caption.json"
python scripts/01_build_index.py $S              # 색인 + 원본 장면 id
python scripts/02_labels_and_splits.py $S        # 문장 규칙 라벨 → 부분집합, 장면 단위 70/10/20 분할
python scripts/03_first_run.py $S --video <stem> # 0단계: 모델별 시간·최대 GPU 메모리
python scripts/04_extract.py $S --only configs/pilot16.txt   # 1단계: 시험 실행 16개 (원본 출력 보관)
python scripts/12_pilot_cards.py $S              # 시험 실행 카드 (q(t), 상호작용 구간, 사건, 근거)
# 2단계: 통과한 경로부터 전체 추출, GPU 4대 병렬
for g in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$g python scripts/04_extract.py $S --shard $g --nshards 4 & done; wait
python scripts/06_calibrate.py $S                # θ, κ, δ_min, ε_M, 기울기, Z 분포 (CN-train만)
python scripts/07_run_rules.py $S                # 규칙 사다리 + R-pvb, τ_C·τ_video는 검증 데이터로 결정
python scripts/13_stress_test.py $S --n 30       # 인식 오류 조작 시험 (CN-val)
python scripts/14_error_attribution.py $S        # 사건 근거표 → 사람 원인 확인 (val)
python scripts/08_build_features.py $S
python scripts/09_train_videomae.py $S           # VideoMAE-B 미세조정 + 768-d 특징
python scripts/10_train_fusion.py $S             # M0 / M0+Raw-q / M0+Raw-q⁺ / M4, seed 3개
python scripts/11_evaluate.py $S [--gt-events events.csv]   # 설정 동결 뒤 테스트 1회
```

영상 하나만 감사하려면:
`python scripts/run_matter_demo.py video.mp4 --caption "Water is poured into the cup ..."`

`work/` 아래 결과물: `index.pkl`, `videos.pkl`, `series/<id>.pkl`, `calib/thresholds_*.pkl`, `results/*.pkl|csv|json`, `pilot_cards/`

## 무엇을 학습하고 무엇을 보정하나

| 부분 | 방식 | 데이터 |
|---|---|---|
| 인식 모델 5종 | 고정 (학습 없음) | — |
| 상태·상호작용·𝒜·r·V1–V6·41차원 특징 | 규칙 | — |
| θ, κ, δ_min, ε_M, 기울기, Z 분포 | 분위수 보정 | CN-train (장면 수 하한 100 / 50, 미달 키는 합치지 않고 Unknown) |
| τ_C ∈ {0.3, 0.5, 0.7}, τ_video (FPR ≤ 10%) | 값 선택 | val |
| VideoMAE-B, 융합 분류기 F | 학습 | train / val |

## 설계 세부 (리뷰 질문에 대한 답)

**1. 인식 오류와 물리 위반의 구분**
- **판정 전에 걸러냄**: 소멸은 다음 중 하나라도 해당하면 "확인 안 됨(Unknown)"입니다.
  - 다른 트랙에 가려짐
  - 화면 가장자리에서 사라짐
  - 같은 이름으로 재검출됨
- **강체 크기 보정**: 강체 크기는 배경 점의 similarity 변환 스케일로 나눕니다. 그래서 MoGe의 장면 전체 스케일 드리프트가 상쇄됩니다 (`tests/test_measure.py`).
- **신뢰도 C와 정상 보정**:
  - C = min(c_trk, c_obs, c_meas, c_int) < τ_C인 사건은 점수에서 빠집니다.
  - θ는 정상 영상의 측정 잡음 분포에서 정합니다.
- **조작 시험 (`13_stress_test.py`)**: 정답이 정의상 정해진 입력으로 인식 오류율을 직접 잽니다.

  | 조작 | 기대 결과 |
  |---|---|
  | 줌 | q ≈ 1, 위반 없음 |
  | 점지도 스케일 잡음 | q ≈ 1 |
  | 추적되지 않는 가림막 | V1/V5 아님 |
  | 물체 지우기 | V1 |
- **사건 근거표 (`14_error_attribution.py`)**: 사건마다 근거 값을 저장합니다. 원인은 AI가 1차로 분류하고 사람이 확인합니다. 분류: 추적 / 깊이 스케일 / 수위 측정 / 상호작용 / 위반 후보.

**2. 상호작용 검출 (`matter/measure/interaction.py`)**

공통 결합 규칙:
1. 프레임별 증거 점수를 계산합니다.
2. 모든 조건이 동시에 만족해야 합니다 (AND = min).
3. 0.2초 이하로 끊긴 구간은 잇습니다.
4. 최소 지속시간 이상인 구간이 [t_s, t_e)가 됩니다.
5. c = min(구간 내 점수 중앙값, 충족 비율)

| 종류 | 증거 | 역할 부호 |
|---|---|---|
| 따르기 | 물줄기 마스크가 두 용기에 닿음, 위쪽 용기 기울기 > 20° 또는 수도꼭지·드리퍼. 물줄기 마스크가 없으면 두 용기 사이 아래 방향 광류를 쓰되 c ≤ 0.4 (𝒜는 넓히고 V6는 Unknown) | 출처 액체 −1, 받는 액체 +1 |
| 닦기 | 도구–액체 2D 접촉 + 깊이 차 ≤ 5% + 도구 이동 | −1 |
| 자르기 | 칼–물체 접촉 + 칼 마스크 광류가 물체 쪽을 향함 | 개수 변화 |

결과(수위 상승, 조각 증가)는 증거로 쓰지 않습니다. 결과를 증거로 쓰면 "부었는데 안 늘었다"를 판정할 수 없게 됩니다.

**3. V6와 잔차**

V6는 별도 규칙이 아니라 같은 잔차 식을 원인 구간 전체(D ≥ 2초) 하나의 창에 적용한 것입니다.

```
r_V6 = max(δ_min(D, role) − σΔ_D, 0, σΔ_D − (κD + θ)),   V6 ⇔ σΔ_D < δ_min
```

- **일반 창**: 받는 쪽은 l = −θ라서 수위가 그대로여도 r = 0입니다. 짧은 창에서는 정상일 수 있기 때문입니다.
- **V6 창**: l = δ_min이라서 "안 늘었음"이 잔차로 잡힙니다.
- **Unknown이 되는 조건**:
  - 보정 키가 부족함
  - **δ_min ≤ ε_M** (하한이 측정 잡음 안에 있음)
  - l > u
- 붓는 쪽은 −Δ로 검사하고 키를 따로 둡니다.
- 받는 쪽이 줄어드는 경우(역방향)는 V1/V3로 잡히고 `reverse` 꼬리표가 붙습니다.
- 참고: δ_min이 정상 따르기 누적 변화의 5번째 백분위수이므로, 정상 따르기 관계의 약 5%는 V6 후보가 됩니다. 이 후보들은 Z가 낮아 τ_video에서 걸러지며, 오탐률은 보고서에 적습니다.

## 알려진 주의점

- **원본 장면 수**: 파일명 규칙(`<scene>_processed_[s|v|k|h|w]`, `<scene>_i2v_a14b*`)으로 묶으면 2,269개입니다. 계획서와 논문 초안에는 4,179개로 적혀 있습니다. 분할을 동결하기 전에 묶는 규칙을 확정하고 문서 숫자를 맞춰야 합니다 (`01_build_index.py`가 실제 수를 출력합니다).
- **SAM 3.1 점수**: SAM 3.1 비디오 API가 내주는 객체별 점수(`out_probs`)를 c_trk로 씁니다. 별도의 tracker 점수는 버전에 따라 노출되지 않을 수 있습니다 (`sam3_tracker.py` 참고).
- **확인되지 않은 부분**: 실제 GPU 실행은 아직 하지 않았습니다. 인식 모델 래퍼 API는 공식 저장소 코드를 기준으로 맞췄지만, 3단계(첫 실행)에서 확인해야 합니다. CPU 테스트가 다루는 범위는 측정·상호작용·엔진·특징·평가·스크립트 연결입니다.
- **원본 출력 보관**: 원본 점지도는 시험 실행 16개와 `--keep-raw` 목록에만 남깁니다 (영상당 수백 MB).

## 라이선스와 데이터

`THIRD_PARTY.md`를 보세요. Physion-Eval 영상과 메타데이터는 이 저장소에 넣지 않습니다(재배포 금지). VideoMAE 가중치는 CC BY-NC 4.0이라 비상업 연구 용도로만 씁니다.
