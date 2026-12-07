# MATTER 측정 파트 수정 계획: 무엇을, 어디서 가져와, 어디에 넣나

> 수정 항목은 **F1~F7**로 부른다. 실험 모델 이름(M0, M4 등)과 헷갈리지 않게 하기 위해서다.

작성 2026-12-05 · 대상 코드 `matter/pipeline.py` (stage B `measure`), `matter/measure/*`, `matter/engine/core.py`
관련 문서: [측정 파트 선행연구 조사](https://claude.ai/artifact/L8qN1juf2yWhRKDLsCnk3e)

---

## 구현 상태 (2026-12-05 밤)

F1~F7 모두 구현했다. 테스트는 기존 42개 + 새 19개 = **61개 통과**. 서버 실행 순서는 `docs/RUN_GPU.md` 5.5절.

| 항목 | 들어간 곳 | 테스트 |
|---|---|---|
| F1 배율 보정 + 공통 모드 | `matter/measure/scale.py`, `rigid_quantity(s_bg_override=)`, `pipeline.measure` | 깊이 1.3배 복원, 무늬 없는 정지 화면, 공통 모드만 거름 |
| F2 용기 연결·중복 병합 | `matter/measure/guards.py` (`assign_container`, `merge_duplicate_containers`) | 같은 컵 두 트랙 → 병합 후 수위 측정 (수정 전 0/13 → 수정 후 측정) |
| F2-b 빠진 액체 마스크 | `pipeline.measure` 액체 구간 | 수정 전 수위 0으로 기록 → 수정 후 Unknown |
| F3 가장자리 | `touches_border` | 테두리에 닿은 컵 → Unknown |
| F4 가려진 용기 윗부분 | `pipeline.measure` (높이/너비 비율) | 윗부분 가림 → Unknown, 카메라가 다가가도 오판 안 함 |
| F4 V6 앞뒤 창 | `engine/core.py rel_delta` (보정 `calibrate.py`도 같은 함수) | 붓는 내내 가려져도 앞뒤 값으로 판정 |
| F5 붓기 | `measure/interaction.py detect_pour(contents=, touch_frac=, tilt_unknown_c=)` | 물줄기가 액체에만 닿아도 인정, 기울기 모름 → 약한 근거 |
| F6 막연한 이름 | `perception/prompts.py GENERIC`, 감사 대상 제외 | 'collection' 제외 |
| F7 커버리지 | `stats["caption_noun_coverage"]` | 놓친 명사 반영 |
| 재측정 도구 | `05_remeasure.py --raw --workers --skip-existing --note`, `05c_compare_measure.py`, `12_pilot_cards.py --series --raw --out` | 합성 원시 파일로 실행 확인 (손상 파일 1개 기록 후 계속) |

**계획에서 바꾼 점:** F4의 용기 높이 검사는 높이 대신 **높이/너비 비율**을 쓴다. 1인칭 영상에서 카메라가 다가가면 컵이 커 보여 높이만으로는 오판하기 때문이다.

**임계값은 모두 초기값이다.** 파일럿 16개 재측정 결과(5.5 ④)를 보고 개발 데이터로만 조정한다.

**새 통계 (영상별 `stats`):** `common_mode_ratio`, `scale_fallback_used`, `edge_excluded_rigid`, `level_reasons`, `containers_merged`, `pour_miss`, `generic_excluded`, `caption_noun_coverage`

---

## 0. 원칙 (먼저 합의할 것)

1. **측정 단계(stage B)만 고친다.** 서버의 원시 인식 결과(`work/raw/*.pkl.gz`)를 다시 재기만 하므로 SAM·MoGe·RAFT를 다시 돌리지 않는다. 지금 돌고 있는 전체 추출은 건드리지 않는다.
2. **선행연구에서는 "아이디어·정의·규칙"만 가져온다. 다른 레포의 코드나 가중치는 복사하지 않는다.** 이유: (a) 대부분 실제 카메라 영상으로 학습돼서 생성 영상에서는 성능을 보장 못 함, (b) 라이선스 미기재 레포가 많음, (c) 남은 일정상 새 모델을 붙일 시간이 없음. 가져온 아이디어는 우리 코드로 다시 구현하고 보고서에 출처를 단다.
3. **모르면 Unknown.** 측정이 의심스러우면 값을 지어내지 않고 U^Q = 0(측정 안 함)으로 둔다. 위반 판정은 측정된 값으로만 한다.
4. **결과(수위 변화)를 원인(붓기) 증거로 쓰지 않는다.** "부었는데 수위가 안 올랐다"(V6)를 판정할 수 있어야 하므로, 붓기 감지에 수위 변화를 쓰면 순환 논리가 된다. 기존 `interaction.py` 원칙을 유지한다.
5. **임계값은 개발용 데이터(파일럿 16개 + 개발 split의 CN)로만 정한다.** 평가 split은 보지 않는다. 정한 뒤에는 `frozen_config.yaml`을 다시 동결하고 `freeze_log.jsonl`에 사유를 남긴다.

---

## 1. 한눈에 보기

| ID | 고칠 문제 (파일럿 근거) | 가져올 곳 | 가져오는 것 | 넣을 곳 | 우선순위 |
|---|---|---|---|---|---|
| F1 | 모든 물체 크기가 함께 튐(1.6배), 무늬 없는 배경에서 배경 정합 실패(평균 실패율 47%) | Video Depth Anything·DepthCrafter, SpatialTrackerV2, 단안 깊이 평가의 중앙값 배율 맞춤 관행(SfMLearner 등) | 문제 정의(프레임별 깊이 배율 흔들림), "프레임마다 배율 하나를 곱해 맞춘다"는 구조, 중앙값 비율 공식 | 새 파일 `matter/measure/scale.py`, `pipeline.measure` 강체 구간 | **1** |
| F2 | 액체 수위가 거의 안 재짐, 용기 중복(glass 5개+jar, bowl/container) | LabPics·LabPics Medical, Mottaghi 외 "See the Glass Half Full", TransProteus | 용기와 내용물을 따로 보고 "어느 용기 안에 있나"로 연결, 양을 용기 기준 비율로 정의, 용기 높이를 입구(림) 기준으로 | `pipeline.measure` 액체 구간, 새 함수 `_assign_container`, `_merge_duplicate_containers` | **1** |
| F2-b | (코드 점검 중 발견) 액체 마스크가 한 프레임 빠지면 수위가 **0(빈 컵)**으로 기록됨 → 가짜 급락·가짜 V6 | GAUGE | "마스크가 비면 값을 채우지 말고 결측으로 둔다" | `pipeline.measure` 액체 구간 | **1** |
| F3 | 화면 가장자리에 잘린 물체 크기가 6배로 튐 | GAUGE, 기존 `edge_frac` 규칙 | 결측 원칙 | 새 함수 `touches_border`, 강체·액체 구간 | **1** |
| F4 | 주전자·손에 가려 컵 측정이 띄엄띄엄, 붓기 앞뒤 값이 비면 V6 판정 불가 | GAUGE, TAO-Amodal, PhysEval | 결측 원칙, "가려짐 ≠ 사라짐", 측정 가능 여부 판정 + 사유 보고 | 액체 구간(용기 높이 일관성), `engine/core.py` V6 앞뒤 창 | **1** |
| F5 | 붓기가 있는 영상인데 붓기 관계를 못 찾음(2/2 실패) | Schenck & Fox, PouringNet | 물줄기와 두 용기를 함께 관찰해 붓기를 정의 | `measure/interaction.py` `detect_pour` | 2 |
| F6 | 'collection', 'pair', 'item' 같은 막연한 이름 → 여러 물체를 한 덩어리로 / 조각 다수 | 자체 규칙 | — | `perception/prompts.py` 목록, `pipeline.measure` 감사 대상 제외 | 2 |
| F7 | 주인공 물체를 아예 못 잡음 | TAO-Amodal (근거만) | — | 통계 보고만 | 보고만 |

---

## 2. 항목별 상세

### F1. 깊이 배율 보정 + 공통 모드 점검

**파일럿 근거**
- `41f1dd7c…`: 잔·얼음 15개가 모두 같은 모양으로 1.6배 커졌다 작아짐. 정상(P) 영상인데 이대로면 오탐.
- `9d852365…`: 크기가 모두 같이 튐.
- `3fc4ceff…`(흰 접시), `426536f2…`: 배경에 무늬가 없어 배경 정합 87~90% 실패. 크기를 거의 못 잼.

**지금 코드가 하는 일**
`rigid_quantity`가 배경 점 400개를 광류로 따라가 기준 프레임과 RANSAC 유사 변환으로 맞추고, 배경 배율 s로 물체 점을 나눈다. 정합에 실패하거나 inlier가 50% 미만이면 그 프레임은 U^Q = 0이다.

**가져오는 것**

| 출처 | 정확히 가져오는 것 | 가져오지 않는 것 |
|---|---|---|
| Video Depth Anything (CVPR 2025), DepthCrafter (CVPR 2025) | 문제 정의: 프레임마다 따로 추정한 깊이는 시간적으로 깜빡이므로 시간 축으로 맞춰야 한다 → 보고서의 문제 정의 근거 | 모델, 코드, 가중치 |
| SpatialTrackerV2 (ICCV 2025) | 구조: 프레임별 깊이에 배율(scale)·이동(shift)을 추정해 곱하고 더해 일관되게 맞추는 모듈. 우리는 학습 없이 배율 하나만 배경에서 추정 | 학습된 네트워크 |
| 단안 깊이 평가의 중앙값 배율 맞춤 (SfMLearner 등에서 널리 쓰는 평가 관행) | 공식: s = median(z_기준) / median(z_예측). 우리는 정답 깊이 대신 기준 프레임의 배경 깊이를 쓴다 | — |
| PVBench | 크기 일관성을 "시간에 따른 크기의 변동계수"로 요약하는 방식 → 보정 효과를 보고하는 지표로 사용 | 벤치마크 코드 |

**우리 코드 변경**

새 파일 `matter/measure/scale.py`에 넣을 함수:

```python
def bg_depth_ratio(z_ref, z_cur, mad_max=0.05, min_pts=30):
    """배경 점의 깊이 비율 r_i = z_cur_i / z_ref_i 의 중앙값 → (s, n, mad, ok).
    log r 의 중앙절대편차(MAD)가 mad_max 를 넘으면 배경이 실제로 움직였다고 보고 ok=False."""

def is_static_camera(bg_flow_mag, px_max=0.5):
    """배경 광류 크기의 중앙값이 px_max 미만이면 카메라 정지. 이때는 같은 픽셀끼리 깊이를 비교한다
    (광류로 점을 따라갈 필요가 없어 무늬 없는 배경에서도 동작)."""

def smooth_log_scale(s, win=3):
    """log s 에 길이 win 중앙값 필터 → 한두 프레임 튀는 배율을 누른다."""

def common_mode_frames(log_a, dev=0.10, spread=0.05, min_objs=2):
    """log_a: [물체 수, 프레임 수] (NaN 허용). 한 프레임에서 측정된 강체가 min_objs 개 이상이고,
    중앙값 |m_t| > dev(약 10% 크기 변화)인데 물체들이 그 중앙값 근처(|log a_k - m_t| < spread)에
    몰려 있으면 True → 카메라·깊이 공통 오차로 보고 그 프레임 크기를 U^Q = 0 으로 둔다."""
```

`pipeline.measure` 강체 구간 순서:
1. 지금처럼 RANSAC 배경 정합을 먼저 시도한다.
2. 실패하면 **대체 경로**: 카메라가 정지했으면 같은 픽셀로, 아니면 광류로 따라간 배경 점으로 `bg_depth_ratio`를 계산한다. `ok`이면 그 s로 물체 점을 나눈 뒤 물체 RANSAC만 수행한다. 이때 신뢰도 `c_meas`는 0.8배로 낮춘다. `rigid_quantity`에 `s_bg_override=None` 인자를 추가한다.
3. 영상의 모든 강체 계산이 끝나면 `common_mode_frames`로 공통 모드 프레임을 찾아 크기를 NaN으로 바꾼다. 개수는 `stats["common_mode_frames"]`에 기록한다.

새 설정 키 (`configs/default.yaml` → `measure:`):
`scale_fallback: true`, `scale_mad_max: 0.05`, `scale_min_pts: 30`, `static_flow_px: 0.5`, `common_mode_dev: 0.10`, `common_mode_spread: 0.05`, `common_mode_min_objs: 2`

**위험과 한계**
- 모든 물체가 정말로 같은 비율로 커지는 위반은 Unknown이 된다. 생성 영상에서 드물다고 보고, 한계로 보고서에 적는다.
- 물체가 하나뿐인 영상에는 공통 모드 점검이 적용되지 않는다(배율 보정만 적용).

**테스트** (`tests/test_measure_fix.py`, 합성 데이터)
- 배경과 물체 깊이를 모두 1.3배로 만든 프레임 → 보정 후 q ≈ 1.
- 물체 두 개가 같은 프레임에서 모두 1.6배 → 공통 모드로 표시.
- 물체 하나만 1.6배 → 표시 안 됨(진짜 위반 후보로 남음).

**성공 기준 (파일럿 재측정)**
- `41f1dd7c…`의 1.6배 튐이 공통 모드로 걸러진다.
- 평균 배경 실패율이 0.47에서 내려간다.
- 강체 측정 비율(q_ok)이 떨어지지 않는다.

---

### F2. 액체 ↔ 용기 연결과 수위 측정

**파일럿 근거**
액체가 있는 영상 대부분에서 수위가 측정되지 않았다(`75ade813…`, `9d852365…`, `426536f2…`, `41f1dd7c…`). 같은 그릇이 bowl/container로, 같은 병이 glass 5개+jar로 중복 추적된 경우도 있었다.

**지금 코드가 하는 일**
액체 마스크와 **겹친 픽셀 수(`_overlap`)가 가장 큰 용기 트랙**을 고른다. 겹침이 0이면 그 액체를 "표면 액체"로 보고 3D 면적을 잰다. 그래서 액체 마스크가 용기 마스크와 살짝 어긋나거나 용기가 여러 트랙으로 쪼개지면 연결이 틀어진다.

**가져오는 것**

| 출처 | 정확히 가져오는 것 | 가져오지 않는 것 |
|---|---|---|
| LabPics / LabPics Medical (Eppel 외) | 용기(vessel)와 내용물(material)을 따로 분할하고, 내용물이 **어느 용기 안에 있는지** 포함 관계로 연결한다는 표현 방식 → 우리 연결 규칙의 근거 | 분할 네트워크, 데이터 |
| Mottaghi 외, "See the Glass Half Full" (ICCV 2017) | 액체 양을 용기 기준 상대량(얼마나 찼나)으로 다룬다 → q = h/H 정의의 근거 | 모델 |
| TransProteus (Eppel 외) | 용기 입구(opening) 평면을 기준으로 용기를 기술 → H를 림(입구)부터 바닥까지로 잡는 근거, H가 프레임마다 크게 달라지면 이상(F4) | 3D 예측 네트워크, 굴절 보정 |

**우리 코드 변경** (`pipeline.py`)

```python
def _merge_duplicate_containers(tracks, container_ids, iou_min=0.6):
    """같이 보이는 프레임들에서 마스크 IoU 중앙값이 iou_min 이상인 용기 트랙을 하나로 묶는다
    (예: bowl#1 과 container#4). 대표 트랙 = 면적 합이 가장 큰 것, 마스크는 프레임별 합집합."""

def _assign_container(liq_track, containers, contain_min=0.5):
    """프레임마다 포함 비율 = |액체 ∩ 용기 상자(채운 사각형)| / |액체| 를 구하고,
    액체가 보이는 프레임들의 중앙값이 가장 큰 용기를 고른다. contain_min 미만이면 None(표면 액체).
    용기 '마스크' 대신 '상자'를 쓰는 이유: SAM 용기 마스크가 내용물 일부를 빼고 잡는 경우가 있음."""
```

- 액체 구간에서 `_overlap` 최대값 선택을 `_assign_container`로 바꾼다.
- 용기 목록은 `_merge_duplicate_containers`를 거친 것을 쓴다.
- `pour` 감지(`interactions`)의 `holder` 계산도 같은 함수를 쓰게 맞춘다.
- 수위를 못 잰 이유를 프레임마다 모아 `stats["level_reasons"]`에 개수로 남긴다. 사유: `no_container`, `tilted`, `few_columns`, `empty`, `occluded`, `edge`, `truncated`, `liquid_missing`, `ok`. 다음 디버깅에서 "왜 안 재졌나"를 바로 볼 수 있다.

새 설정 키: `measure.container_merge_iou: 0.6`, `measure.liquid_contain_min: 0.5`

**성공 기준**
- 파일럿 액체 영상의 수위 측정 비율이 올라간다.
- `level_reasons`에서 `no_container`, `few_columns` 비중이 줄어든다.

### F2-b. 액체 마스크가 빠진 프레임을 "빈 컵"으로 읽는 문제 (코드 점검 중 발견)

**지금 코드**
`lv = fill_level(cm, lm if lm is not None else np.zeros(G, bool), …)`라서 그 프레임에 액체 마스크가 없으면 액체 픽셀 0개가 된다. 그러면 `fill_level`이 `q = 0, reason="empty"`를 **유효한 값**으로 돌려준다. SAM이 한 프레임만 액체를 놓쳐도 "물이 순간 사라졌다"는 가짜 위반이 생기고, 붓는 동안 놓치면 "부었는데 안 찼다"는 가짜 V6가 생긴다. 파일럿 `e7b03a57…`에서 "아래 컵 수위가 0으로 일정"이라 V6 후보로 봤던 것도 이 문제일 수 있어서 다시 확인해야 한다.

**가져오는 것:** GAUGE의 결측 처리 원칙(마스크가 빈 프레임은 값을 채우지 않고 결측으로 둔다).

**변경**
`empty`(q = 0)는 **그 액체 트랙이 이 용기 안에서 아직 한 번도 보이지 않았을 때만** 유효하다. 예: 붓기 전 빈 컵. 한 번이라도 보인 뒤에 마스크가 빠지면 `liquid_missing` → U^Q = 0이다.

**테스트:** 액체가 프레임 0~4에 있고 5에서 마스크가 빠지는 합성 예 → 프레임 5는 NaN이어야 한다(0이면 실패).

---

### F3. 화면 가장자리에 잘린 물체 제외

**파일럿 근거:** `71e9e3d2…`에서 화면 밖으로 반쯤 나간 도구 크기가 6배로 튐. `b9620c1f…`의 굴착기도 가장자리에 걸림.

**가져오는 것:** GAUGE의 결측 원칙. 기존 존재 판정의 `edge_frac`(화면을 떠나는 경우 구분) 규칙과 같은 생각을 크기·수위에도 적용한다.

**변경**
`touches_border(mask, px=1)` 함수를 추가한다(마스크 해상도에서 테두리 px 픽셀과 닿으면 True). 강체 크기와 액체 수위(용기 마스크 기준) 모두 닿은 프레임은 U^Q = 0이고, 사유는 `edge`다. 존재(사라짐·나타남) 판정은 기존 규칙 그대로 둔다.

새 설정 키: `measure.edge_exclude_px: 1`

**테스트:** 테두리에 닿은 마스크 → 해당 프레임 q = NaN.

---

### F4. 가려짐: 수면이 안 보이면 재지 않고, V6는 붓기 앞뒤로 판정

**파일럿 근거:** `75ade813…`은 붓는 주전자에 가려 컵 측정이 띄엄띄엄이다. 지금 V6는 붓기 시작 시각과 끝 시각에 **가장 가까운 한 샘플**만 보기 때문에(`norm_delta`), 그 순간이 가려져 있으면 V6가 아예 판정되지 않는다.

**가져오는 것**

| 출처 | 가져오는 것 | 가져오지 않는 것 |
|---|---|---|
| GAUGE | 결측을 채우지 않는 원칙 | — |
| TAO-Amodal | "가려짐을 사라짐으로 착각하면 안 된다", 기존 추적기는 심하게 가려지면 실패한다 → 가려짐 표시가 필요한 근거 | 데이터셋(승인제), 아모달 확장기 |
| PhysEval | 측정 가능 여부를 먼저 판정하고 버린 샘플의 사유를 함께 보고 → 커버리지 보고 방식 | 코드 |
| pix2gestalt, S-AModal, Amodal SAM | **이번엔 안 씀.** 가려진 내용물을 생성 모델이 "그럴듯하게" 그려 넣으면 보존 위반을 덮거나 만들어 낸다 | 전부 |

**변경 1: 용기 높이 일관성** (`pipeline.measure` 액체 구간, TransProteus의 입구 기준 아이디어)
용기 높이 H를 가려지지 않은 프레임들의 중앙값과 비교한다. H_t < 0.85 × 중앙값이면 손이나 주전자가 용기 윗부분을 가려 용기 마스크가 잘린 것으로 보고 U^Q = 0, 사유 `truncated`로 둔다. 비율이 잘못 계산되는 것을 막기 위해서다.

**변경 2: 앞쪽을 가리는 물체** (기존 "안에 넣은 물체" 검사 확장)
지금은 용기 안쪽(림 아래)에 다른 마스크가 2% 넘게 겹치면 조용히 건너뛴다. 이것을 사유 `occluded`로 기록하고, 손·도구·다른 용기를 모두 포함하는지 확인한다.

**변경 3: V6 앞뒤 창** (`engine/core.py`)
`norm_delta`에 수위 전용 경로를 추가한다. 붓기 시작 t_s **이전 0.5초** 창의 유효 수위 중앙값과 끝 t_e **이후 0.5초** 창의 중앙값을 비교한다. 창에 유효 값이 없으면 최대 1초까지 바깥으로 넓힌다. 그래도 없으면 NaN(Unknown)이다. 예를 들어 붓는 2초 동안 주전자가 컵을 가려도, 붓기 전 "1/3"과 붓기 후 "1/3"이 보이면 "부었는데 그대로"라고 판정할 수 있다.
- 이 변경은 엔진 보정값(06 calibrate)에 영향을 주므로 **재측정 후 06부터 다시** 돌린다.

새 설정 키: `measure.container_height_min_ratio: 0.85`, `interaction.v6_window_s: 0.5`, `interaction.v6_search_s: 1.0`

**성공 기준**
- 액체 영상마다 "수위를 잰 프레임 비율"과 "V6를 판정할 수 있었던 붓기 비율"을 보고한다.
- 수정 후 판정 가능한 붓기가 늘어난다.

---

### F5. 붓기 감지

**파일럿 근거:** `75ade813…`(주전자→컵), `e7b03a57…`(위 그릇의 액체+물줄기는 잡힘) 모두 붓기 관계를 못 찾음.

**지금 코드 (`detect_pour`)**
붓기로 인정하는 조건:
- 물줄기 마스크가 **두 용기 마스크에 동시에 닿고**(팽창 3픽셀),
- 위쪽 용기의 기울기가 20도를 넘어야 한다(기울기를 모르면 불인정).

**가져오는 것:** Schenck & Fox(로봇 붓기에서 액체·물줄기를 직접 관찰), PouringNet(붓는 동안 양을 추적)에서 "붓기 = 물줄기 + 출발 용기 + 도착 용기를 함께 관찰"이라는 정의. 우리 기존 설계와 같다. 네트워크는 가져오지 않는다.

**변경 (조건 완화, 순환 금지 원칙 유지)**
1. **액체 마스크도 그 용기의 일부로 친다.** 물줄기가 위 그릇의 **액체**에만 닿아도 그릇에 닿은 것으로 본다(`e7b03a57…` 사례). F2의 `_assign_container` 결과를 쓴다.
2. **닿음 판정의 팽창 크기를 마스크 크기에 비례시킨다.** max(3, 대각선 길이의 1%) 픽셀이다. 1/4 해상도 마스크에서 3픽셀은 너무 빡빡하다.
3. **기울기를 모를 때(마스크가 둥글어 축이 불안정)는 거부하지 않는다.** 물줄기의 위쪽 끝이 출발 용기 아래쪽 절반에 닿아 있으면 인정하되, 신뢰도 c를 0.5로 제한한다. c가 낮으면 V6는 τ_C 아래라 Unknown으로 남고, 허용 변화 𝒜(오탐 감소)에는 쓰인다.
4. **진단 기록:** 붓기 단어가 캡션에 있는데 관계를 못 찾은 영상은 사유를 `stats["pour_miss"]`에 남긴다. 사유: `no_stream_track` / `stream_touches_lt2` / `tilt_unknown` / `too_short`. 물줄기 프롬프트가 추출 단계에서 아예 안 들어간 경우(`no_stream_track`)는 이번 재측정으로 못 고치므로 한계로 보고한다.
5. **쓰지 않는 것:** 수위 변화(결과)를 붓기 증거로 쓰지 않는다(원칙 4).

**테스트:** 물줄기가 위 용기의 액체에만 닿는 합성 마스크 → 붓기 관계 1개, src/dst가 맞음.

---

### F6. 막연한 이름 제외

**파일럿 근거:** 'collection'(쇠공 여러 개를 한 덩어리로), 'pair', 'item'(조각 다수, ID 전환 47).

**변경**
- `perception/prompts.py`에 `GENERIC = {"collection", "pair", "item", "items", "set", "group", "thing", "things", "object", "objects", "stuff", "bunch"}`를 추가한다. 다음 추출부터는 프롬프트에서 뺀다(지금 돌고 있는 추출에는 영향 없음).
- 이번 재측정에서는 `pipeline.measure`에서 이런 이름의 트랙을 **감사 대상에서 제외**한다. 위반으로 세지 않고 `stats["generic_excluded"]`에 개수만 기록한다.

출처: 선행연구 없음(자체 규칙). 보고서에는 "캡션 명사 중 집합 명사는 단일 물체로 추적할 수 없어 제외"라고 적는다.

---

### F7. 주인공 물체를 놓친 경우

`8a552979…`(구르는 쇠공을 못 잡고 전선만 잡음)처럼 인식 자체가 놓친 건 재측정으로 못 고친다. 캡션 명사 중 트랙이 하나라도 잡힌 비율을 `stats["caption_noun_coverage"]`로 보고해 커버리지 한계로 적는다. 근거로 TAO-Amodal의 "심한 가려짐·소멸 상황에서 기존 추적기 실패"를 인용한다.

---

## 3. 진행 순서와 확인 방법

| 단계 | 할 일 | 어디서 | 확인 |
|---|---|---|---|
| 1 | F2-b, F3, F1, F2, F4(변경 1·2) 구현 + 합성 테스트 | 로컬 코드 → git push | `pytest` 전부 통과 (기존 42개 + 새 테스트) |
| 2 | `05_remeasure.py`에 `--raw` 옵션(원시 결과 폴더 지정)과 `--workers` 옵션(CPU 병렬, 영상 단위) 추가. 단일 프로세스로는 3,231개에 하루 가까이 걸릴 수 있음 | 로컬 | 파일럿 16개로 영상당 시간 측정 |
| 3 | 파일럿 16개 재측정: `python scripts/05_remeasure.py $S --raw raw_pilot_v1 --out series_pilot_v2` | 서버 (추출과 동시에 돌려도 됨, CPU만 씀) | v1 대비 표: q_ok, bgF, unknown, `level_reasons`, `common_mode_frames` |
| 4 | 파일럿 카드 그림 다시 보기 (1.6배 튐, 가장자리 6배, 수위 0 사례) | 서버 → 사진 | 눈으로 확인 |
| 5 | F5(붓기), F4 변경 3(V6 앞뒤 창), F6 구현 | 로컬 | 테스트 |
| 6 | 전체 추출이 끝나면(12/6 오전) 전체 재측정 → `series_v2` | 서버 | 개수 = 추출 개수 |
| 7 | 개발 split CN 영상 오탐률 수정 전후 비교 → 임계값 확정 → 재동결 | 서버 | 오탐률 하락, 커버리지 보고 |
| 8 | 06 calibrate → 07 rules → 08 features → 10 fusion → 11 evaluate (M0 vs M4) | 서버 | — |

**보고서에 남길 표 (수정 전/후)**
- 강체: 측정 비율, 배경 실패율, 공통 모드 프레임 비율, 크기 변동계수(CN 영상)
- 액체: 수위 측정 비율, 못 잰 사유 분포, 판정 가능한 붓기 비율
- 전체: CN 오탐률, Unknown 비율

---

## 4. 하지 않는 것 (이유)

| 안 하는 것 | 이유 |
|---|---|
| 가려진 수면을 생성 모델로 채우기 (pix2gestalt 등) | 없는 액체를 그려 넣어 보존 위반을 덮거나 만들어 냄 |
| 액체 절대 부피(mL) 추정 (LabLiquidVision 등) | 실험실 사진 학습이라 생성 영상에서 신뢰 불가. 보존 위반은 상대 변화로 판정 가능 |
| 투명 용기 굴절 보정 (TransProteus 3D 예측) | 일정·도메인 차이 |
| 새 깊이 모델로 재추출 (Video Depth Anything, DepthCrafter, SpatialTrackerV2) | 재추출 필요. 시간이 남으면 소수 영상으로 비교 실험만 |
| 다른 레포 코드 복사 | 라이선스 미기재 다수. 아이디어만 재구현하고 출처 표기 |

---

## 5. 출처

- Video Depth Anything: https://arxiv.org/abs/2501.12375
- DepthCrafter: https://arxiv.org/abs/2409.02095
- SpatialTrackerV2: https://spatialtracker.github.io
- MoGe / MoGe-2: https://github.com/microsoft/moge
- PVBench: https://arxiv.org/abs/2610.26711
- GAUGE: https://arxiv.org/abs/2608.05948
- PhysEval: https://neurips.cc/virtual/2026/poster/139832
- TAO-Amodal: https://arxiv.org/abs/2312.12433
- S-AModal: https://arxiv.org/abs/2409.14095 · pix2gestalt: https://gestalt.cs.columbia.edu/
- LabPics / TransProteus / LabLiquidVision / Mottaghi / Schenck & Fox / PouringNet: 선행연구 조사 문서의 "액체 수위·양 추정"과 "용기·액체 분할과 3D 형상" 표 링크 참고

---

## 코드 검수 반영 (12/06, @자연 검수, 측정 고정 직후)

측정 코드 고정(cbfe8ed) 뒤 검수에서 나온 버그 수정. 고정 원칙("test 전, 기록을 남기는 버그 수정만")에 따른다.

| 항목 | 위치 | 수정 | 재측정 |
|---|---|---|---|
| 받는 용기(강체)에 붙던 `pour +1` 관계 | `pipeline.measure` | 삭제. 붓는 동안 용기 크기 검사가 Unknown이 되던 비대칭 해소 | 필요 |
| 닦기 관계마다 `@unswept` 중복 추가 | `pipeline.measure` | 액체 하나당 닦인 영역의 합집합으로 한 번만 | 필요 |
| 붓기 관계 부착이 `info` 조건 안 | `pipeline.measure` | 조건 밖으로 (현재 결과 동일) | — |
| 사건 병합 시 C = max | `engine/core.py merge`, `resolve`, `trusted` | 병합 사건이 원래 창들(`parts`)을 보존하고, τ_C를 쓰는 모든 곳(점수·특징·평가·진단·카드)이 `trusted()`로 C < τ_C인 창을 먼저 버린 뒤 다시 병합. 어떤 τ_C에서도 "거른 뒤 병합"과 같음(무작위 검사 테스트). 첫 수정(`keep.C`)은 신뢰할 수 있는 약한 창까지 버리는 반대 문제가 있어 재검수에서 교체 | 아니요 (07부터) |
| 물질·패턴별 재현율 라벨 | `11_evaluate.py` | LLM 라벨 열이 있으면 사용 | 아니요 |
| HN 600개 상한 | `11_evaluate.py` | 보조 지표 `AUROC_wHN`, `AP_wHN` (test HN에 (HN+HN_rest)/HN 가중) | 아니요 |
| E5 정밀도 범위 | `11_evaluate.py` | test CN·HN 영상의 오탐(영상당 사건 수, 오탐 영상 비율) 별도 보고 | 아니요 |
| 존재 사건 Z 동점 | `07_run_rules.py` | `discrete_share` (신뢰 사건 중 존재 사건 비율) 기록 | 아니요 |
| transformers 버전 | `requirements.txt` | 서버 버전 `==5.23.0` 고정 | — |
| 융합 분류기의 train 특징 (재검수) | `09_train_videomae.py --fold`, `09b_crossfit_features.py`, `10 --vfeat-tag cf`, `11 --fusion-tag cf` | train 영상 특징을 그 영상을 안 본 fold 모델(장면 단위 5-fold, 양성 장면 균등)에서 뽑음. val·test는 전체 모델. 교차 특징이 있으면 메인, 기존 특징은 비교용 | 아니요 |
| z_tie_rate 기준 (재검수) | `07_run_rules.py` | `trusted()`를 거친 사건으로 계산 (영상 점수와 같은 기준) | 아니요 |

고치지 않은 것: 프롬프트 중복 제거의 부분 문자열 문제(teapot→tea 등)는 추출이 끝나 SAM 재실행 없이는 바꿀 수 없어 보고서 한계로 둔다. 보정(겹치지 않는 창)과 판정(겹치는 창)의 조건 차이는 θ를 보수적으로 만드는 방향이라 유지하고, α는 "보정 창 기준"으로 적는다.

---

## 보정 수정 (12/06 밤, 재보정 전에 기록)

**배경:** 전체 재측정 뒤 첫 06 보정(`fcf4db1`)에서 θ가 강체 크기 2개 키만 만들어지고 κ·δ_min은 0개였다. CN-train 474장면 중 용기 속 액체 수위 장면은 50개이고, 그중 기준 계산에 쓸 수 있는 장면은 2개였다. 주원인은 캡션에 붓기 단어가 있고 붓기 관계가 없을 때 액체 전체 구간에 붙는 `pour_ctx`가 보정 창을 모두 빼고, 판정 때는 κ(pour_ctx)가 없어 Unknown이 되는 것이다. 진단 표와 검토는 「MATTER 보정 문제와 수정 제안」(혜진)과 「항목별 대응」(자연) 문서에 있다.

**원칙:** 실험의 핵심은 재료별 보존 판정(강체와 액체)이다. 액체가 검사되지 않으면 핵심 주장이 빠지므로, 아래 수정을 test 평가 전에 반영한다.

| 항목 | 내용 |
| --- | --- |
| ① pour_ctx 전용 θ | CN 영상에서 다른 관계와 Unknown 문맥 없이 `pour_ctx`만 걸린 W_s 창으로 θ_pour를 만든다. 키는 `(재료, 양, W_s, "pour_ctx")`. 판정은 R-full(관계 사용)에서만 하며, `pour_ctx` 안에서는 짧은 창(V1·V2)에 θ_pour를 쓰고 긴 창(V3·V4)은 검사하지 않는다(서서히 변하는 것은 허용, 12/06 결정). κ(pour_ctx) 경로는 없앤다(`BOTH_WAYS`에서 제외). θ 조회는 `core.theta_of()` 하나로 모아 `admissible`, Q1 잡음 필터, V5가 같은 θ를 쓴다. null 분포는 문맥별로 나누지 않는다. |
| ② 최소 데이터 규칙 | θ는 **원본 장면 20개 이상이면서 창 300개 이상**, 나머지(slope, κ, δ_min, ε_M, 존재 사건 비율)는 **장면 10개 이상**. 계획서 v3의 100 / 50장면은 액체에서 도달할 수 없다. 장면 단위 bootstrap 95% CI는 보고만 하고 통과 기준으로 쓰지 않는다. 표본이 10–20개인 κ는 보고서에서 "관측된 최대 속도"로 적는다. |
| ③ HN-train 보정 사용 | 하지 않는다. |
| 사다리 | 코드는 그대로 두고, 결과 표를 강체와 액체로 나눠 단계별 검사 가능 비율을 함께 낸다(R-mat·R-mat-obs는 관계를 쓰지 않아 기본 θ가 없는 용기 속 액체가 Unknown). |
| 출력 | `thresholds_mat.csv`에 키별 창 수(`windows`) 추가. 06이 θ 키별 값과 V1·V2 null 크기를 출력(액체 Z 상한 확인용). |

| 캡션 문맥 단어 (측정 단계, 재측정) | `pipeline.measure`의 붓기·열·먹기·섞기 단어를 부분 문자열 대신 **단어 단위 활용형**으로 매칭(`POUR_RE`, `HEAT_RE`, `EAT_RE`, `MIX_RE`). train 캡션 진단: "eat"이 1,416개 캡션에 걸렸으나 creating 796, featuring 211, features 196, beneath 107, meat 76 등 거의 모두 오탐(실제 drink 23). 붓기 532개 중 404개가 "filled"(담겨 있는 상태). 그냥 "filled"는 붓기가 아니고 "being / gets filled"만 붓기로 본다. 단어 목록은 데이터나 전문가 설명문(라벨)을 보지 않고 **단어 뜻(사전) 기준으로 넉넉하게** 만든다(동사 활용형 포함). 붓기(액체 이동): pour, fill(채우는 동작), refill, decant, drip, dribble, trickle, spill, flow, stream, splash, squirt, spray, gush, cascade, leak, overflow, drain, siphon, ladle, dispense, drizzle, squeeze, spout, slop, empty(동사), top up, being filled (그림 1 사례 "coffee drips into a jar"). 열·상변화: melt, dissolve, boil, simmer, heat, preheat, thaw, freeze, evaporate, condense, sizzle, fry. 먹기·마시기: eat, bite, chew, drink, sip, swallow, gulp, slurp, lick, taste, nibble, munch, devour, consume, feed, suck. 섞기·흔들기: mix, stir, whisk, blend, shake, swirl, churn, froth, foaming, agitate, slosh, emulsify, mixer, blender. 명사로 흔히 쓰이는 bit, foam, steam, fries는 뺀다. 재측정 전 train 캡션 집계(캡션은 모델 입력이므로 원칙과 충돌하지 않음, 자연 검토)로 명사·다른 뜻 오탐을 확인해 drink·drinks("pours a drink", 붓기와 겹친 17개), consume(불길이 태우다), condense·condensation(차가운 컵 겉 물방울)을 추가로 뺐다. 집계: train 2,244캡션 중 붓기 476, 열 333, 먹기 65, 섞기 386. 이어서 단어별 캡션 예시를 보고 관용구·물건 이름 "a splash of color", "a mix of", 명사 ladle·ladles를 뺐다. 이 문맥은 액체(먹기는 음식, 열은 얼음 포함)에만 적용되므로 액체가 없는 영상의 오탐("a stream of embers", "flow of traffic")은 영향이 없다. **이 목록으로 고정**하고, 보고서에는 캡션 문맥 규칙으로 붓기 문맥·Unknown이 된 액체 비율을 적는다. fillet, downpour, wheat, freezer, mixture는 제외하고 mixer·blender는 섞기로 포함한다. SAM 프롬프트(`prompts.py`)의 단어 검사는 추출이 끝나 바꾸지 않는다. |

결정 순서: 캡션 단어 수정 → 전체 재측정 → 이 규칙으로 06을 다시 돌린다. 캡션 단어 매칭을 고치면(측정 단계, 재측정 필요) 그 수정과 재측정이 06보다 먼저다.

## v4 스위치 (12/7 밤, 사전 등록 9절)

| 스위치 (`configs/default.yaml` measure.*) | 기본값 | 내용 |
|---|---|---|
| `material_source` | `noun_table` | M1: 어휘집 밖 캡션 명사의 재질을 `docs/noun_materials.csv`에서 가져온다(`clip` = 예전 CLIP 판정) |
| `level_channel_split` | `true` | M4: 수위 표본마다 채널(abs/rel/area)을 저장, 창 두 끝 채널이 다르면 Unknown |
| `occlusion_depth` | `false` | M3: 깊이로 앞에 있을 때만 가림, 받치는 면 제외, 손은 수면선을 가릴 때만 |
| `observability` | `false` | M2: 가파른 시점·얕은 용기·짧은 수면선·액체 기둥 없음이면 Unknown |

M2·M3를 켤지는 12/11에 `27_choose_measure.py`가 사람 기준(7.1)으로 정하고 `work/measure_choice.txt`에 쓴다. 새 수위 사유: `steep_view`, `shallow`, `short_surface`, `no_column`, `occluded:hand@surface`.
