# GPU 서버 실행 순서 (MATTER)

GPU 서버에서 처음부터 끝까지 이 순서대로 치면 된다. 각 단계 끝의 **확인**이 통과해야 다음으로 넘어간다.
막히면 그 단계의 출력(에러는 전체)을 그대로 복사해 두고 멈춘다.

- 마감: 발표 12/16, 보고서·코드 12/20
- 필수 결과: **M0(VideoMAE-B) vs M4(M0 + MATTER 41차원)** 비교 (E3, AUROC). 나머지는 시간 남으면.
- 처리 영상: **약 2,500개** (v3.15 시간 예산: P 전부, CN 전부, HN 600개를 원본 장면 단위로 표본 추출, P_unk 제외. `configs/default.yaml`의 `data.subset_max`). 2단계 출력에 `subset caps` 줄로 실제 개수가 찍힌다.
- 서버: **RTX 3090 (24GB) × 4장**. 전체 추출은 4장에 나눠 돌리고(5단계), 나머지 단계는 1~2장이면 된다.
- 경로는 아래에서 `/data/physion_eval`로 가정했다. 다르면 `S=` 한 줄만 바꾸면 된다.

---

## 0. 서버 확인과 데이터 옮기기

```bash
nvidia-smi                 # GPU 개수·VRAM (24GB 이상 권장, RTX 3090 기준으로 맞춰 둠)
df -h ~ /data              # 여유 공간: 영상 24GB + 모델 약 40GB + 결과 수십 GB
conda --version            # 없으면 Miniconda 설치
```

**데이터** (영상 약 24GB + 메타데이터 JSON 하나). 둘 중 하나:

(a) 서버에서 바로 받기 (빠름)
```bash
hf download PhysionLabs/Physion-Eval --repo-type dataset --local-dir /data/physion_eval
find /data/physion_eval -name "all_metadata_with_caption.json"      # JSON 위치 확인
find /data/physion_eval -name "*.mp4" | head -3                     # 영상 폴더 위치 확인
```

(b) 데스크탑에서 올리기 (Windows PowerShell에서)
```powershell
scp -r "C:\Users\강혜진\Downloads\videos\videos" 아이디@서버주소:/data/physion_eval/videos
scp "C:\Users\강혜진\Downloads\inspect_PhysionLabs__Physion-Eval\meta\all_metadata_with_caption.json" 아이디@서버주소:/data/physion_eval/meta/
```

**확인:** `ls /data/physion_eval/videos | wc -l` 가 9,569 근처.

---

## tmux (창 닫혀도 계속 돌게)

```bash
tmux new -s matter          # 새 세션 만들기
# 작업 중 빠져나오기: Ctrl-b 누르고 손 뗀 뒤 d
tmux attach -t matter       # 다시 들어가기 (SSH 끊겼다 다시 접속했을 때도)
# 창 하나 더: Ctrl-b c / 창 이동: Ctrl-b 0, Ctrl-b 1 ...
```

오래 걸리는 명령은 **전부 tmux 안에서** 돌린다.

---

## 1. 설치 (한 번만, 30분~1시간)

SAM 3.1 가중치는 승인제다. **먼저** 브라우저에서 Hugging Face의 `facebook/sam3.1` 페이지에 들어가 접근 신청을 한다
(승인까지 시간이 걸릴 수 있으니 서버 가기 전에 미리 해 두면 좋다). 토큰은 HF 설정 → Access Tokens에서 Read 권한으로 만든다.

```bash
tmux new -s matter
git clone https://github.com/mcguiver909/MATTER.git matter && cd matter
bash env/setup.sh matter          # Python 3.12, torch 2.10 (CUDA 12.8), SAM 3, MoGe
conda activate matter
hf auth login                     # 토큰 붙여넣기
bash scripts/download_models.sh   # SAM 3.1, MoGe-3, DINOv2, CLIP, VideoMAE-B, RAFT, Qwen3-8B
python scripts/00_check_env.py
```

**확인:** `00_check_env.py`에 GPU가 보이고 모델 접근이 전부 OK. SAM 3.1에서 403/gated 에러면 승인이 아직 안 난 것
→ 승인 기다리는 동안 2단계(라벨)는 먼저 돌릴 수 있다.

> 앞으로 새 터미널을 열 때마다: `cd ~/matter && conda activate matter` 후 아래 `S=` 줄을 다시 친다.

```bash
S="--set paths.videos=/data/physion_eval/videos paths.metadata=/data/physion_eval/meta/all_metadata_with_caption.json"
```

---

## 2. 색인·라벨·분할 (GPU 1대, 30분 정도)

```bash
python scripts/01_build_index.py $S                 # 9,569개 영상, 2,269개 원본 장면
python scripts/02b_llm_statement_labels.py $S       # Qwen3-8B로 전문가 문장 12,946개 라벨 추출
python scripts/02_labels_and_splits.py $S           # P / P_unk / P_out / HN / CN / U, 장면 단위 7:1:2 분할
python scripts/15_review_stats.py $S --check-csv configs/label_check_40_hyejin.csv
```

**확인:**
- `02_labels_and_splits` 출력의 부분집합별 개수 (P, HN, CN이 수백~수천 단위로 나와야 함)
- `15_review_stats` 출력의 **LLM 추출 vs 혜진 확인 40문장 정확도·κ** → 보고서에 그대로 쓴다 (사진 찍어 두기)
- 02b가 GPU 메모리 부족(OOM)으로 죽으면: `python scripts/02b_llm_statement_labels.py $S --batch-size 8`

---

## 3. 첫 실행: 영상 1개 (몇 분)

```bash
python scripts/03_first_run.py $S --video P01_102_113_babb379c10836c19_i2v_a14b
```

**확인 (출력 JSON에서):**
- 에러 없이 끝남
- `peak_gpu_GB` — GPU VRAM 안에 들어오는지
- `sam_score_source` — 추적 점수(tracker)가 잡히는지
- `objects` — 물체가 1개 이상 잡히고 q 값이 있음
- 단계별 `_s`(초)를 더한 값 = **영상 1개당 시간**.
  전체 추출 예상 시간 ≈ 이 값 × 2,500 ÷ 4 (3090 4장). 영상당 1분이면 약 10시간 = 하룻밤.

에러가 나면 **출력 전체를 복사**해서 가져온다. (SAM 3.1·MoGe 연결 부분이라 처음엔 고칠 게 나올 수 있다.
코드를 고쳐서 push하면 서버에서는 `git pull`만 하면 된다.)

---

## 4. 시험 실행: 16개 (30분~1시간)

```bash
python scripts/04_extract.py $S --only configs/pilot16.txt
python scripts/12_pilot_cards.py $S
```

시험 실행 16개는 원본 인식 출력(`work/raw/`)도 같이 저장된다.

**확인:** `work/pilot_cards/` 의 카드를 넘겨 보며 `pilot_results.csv`의 모듈별 칸(분할 / 추적·ID / 깊이·크기 / 상호작용 / 판정)에
O/X만 표시한다. 대부분 통과면 다음 단계로. 특정 모듈이 계속 실패하면 그 카드 몇 장을 들고 와서 고친다.
측정만 고칠 때는 인식을 다시 돌릴 필요 없이 `python scripts/05_remeasure.py $S` 로 저장된 원본에서 측정만 다시 한다.

> 이 단계 카드에는 판정(위반/정상)이 아직 비어 있을 수 있다. 임계값은 6단계에서 만들어진다.

---

## 5. 전체 추출 (가장 오래 걸림, GPU 여러 대면 나눠서)

**주의:** 처음 전체 추출을 시작하는 순간 설정이 동결된다(`work/frozen_config.yaml`). 이후 설정을 바꾸면 스크립트가 거부한다.
꼭 바꿔야 하면 `--allow-change --note "이유"` 를 붙이고, 그 기록은 보고서에 쓴다.

3090 4장. 먼저 `nvidia-smi`로 비어 있는 GPU 번호를 확인하고 `GPUS=`에 적는다 (4장 다 비면 그대로):
```bash
GPUS="0 1 2 3"                       # 예: 1번이 사용 중이면 GPUS="0 2 3"
N=$(echo $GPUS | wc -w); i=0
for g in $GPUS; do
  CUDA_VISIBLE_DEVICES=$g nohup python scripts/04_extract.py $S --shard $i --nshards $N > work/extract_$i.log 2>&1 &
  i=$((i+1))
done
```
나중에 GPU 수가 바뀌어도 이어서 돌릴 수 있다 (끝난 영상은 건너뛰므로 `GPUS`만 바꿔 다시 실행).
GPU 1대면: `python scripts/04_extract.py $S`

- 중간에 끊겨도 **같은 명령을 다시 치면 이어서** 한다 (이미 끝난 영상은 건너뜀).
- 예상: 영상당 0.5~1.5분 → **반나절 안팎** (3단계에서 잰 값으로 다시 계산)
- 진행 확인: `tail -n 3 work/extract_*.log` / 끝난 개수: `ls work/series | wc -l` (목표 약 2,500 — 2단계 출력의 P + HN + CN 합)
- 실패한 영상: `work/logs/extract_fail_*.txt` (영상 몇 개 실패는 괜찮다. 수백 개면 들고 오기)

끝나면:
```bash
python scripts/05b_resolve_p_unknown.py $S          # "물질 안 적힌" 위반을 영상 속 물질로 배정
```

---

## 6. 보정 (CPU, 수십 분)

```bash
python scripts/06_calibrate.py $S
```

**확인:** `work/calib/sample_counts.csv` (물질×양 조합별 원본 장면 수). 장면 수 부족 경고가 많으면:
```bash
python scripts/06_calibrate.py $S --crossfit
```

---

## 7. 규칙 엔진 (CPU)

```bash
python scripts/07_run_rules.py $S
```
R-agn → R-mat-obs → R-mat → R-full(MATTER), R-pvb, R-pvb-cal. τ_C·τ_video는 검증 분할에서만 고른다.

---

## 8. 특징·학습 (GPU) ← 필수 비교 M0 vs M4가 여기

```bash
python scripts/08_build_features.py $S --caption
```

VideoMAE-B 미세조정. e3(메인)이 필수, e4는 여유 있으면. GPU가 2대 이상이면 동시에:
```bash
CUDA_VISIBLE_DEVICES=0 python scripts/09_train_videomae.py $S --task e3 > work/vmae_e3.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python scripts/09_train_videomae.py $S --task e4 > work/vmae_e4.log 2>&1 &
```

융합 모델 (3 seeds):
```bash
python scripts/10_train_fusion.py $S --models required     # 급할 때: M0, M4 등 필수만
python scripts/10_train_fusion.py $S                       # 시간 되면 전부 (절제 포함)
python scripts/10_train_fusion.py $S --task e4             # e4 VideoMAE 끝났으면
python scripts/10_train_fusion.py $S --sizes               # 선택: 분류기 크기 점검
```

**확인:** 로그의 `M0 seed …: val AUROC` 와 `M4 seed …: val AUROC` 를 비교해 본다 (아직 테스트 아님).

---

## 9. 검증 분할 분석 (테스트 전에)

```bash
python scripts/13_stress_test.py $S          # 확대·흔들림·가림·지우기 조작 → 인식 오류 vs 위반 구분
python scripts/14_error_attribution.py $S    # 사건별 원인 첫 추정 (val)
```

---

## 10. 테스트 평가 (한 번만!)

여기서부터는 설정을 더 바꾸지 않는다.

```bash
python scripts/17_build_gt_events.py $S                                       # E5 사건 정답
python scripts/11_evaluate.py $S --gt-events work/results/gt_events_test.csv  # 최종 표
```

시간 남으면:
```bash
python scripts/18_sensitivity.py $S          # 인접 설정값에서 결과가 뒤집히는지
python scripts/19_diagnostics.py $S          # 생성 모델 × 물질 × 위반 유형, best-of-N
```

---

## 11. 결과 챙겨 오기

큰 파일(`work/series`, `work/raw`, VideoMAE 체크포인트)은 빼고 결과만 묶는다.
```bash
cd ~/matter
tar czf matter_results.tar.gz work/results work/calib work/pilot_cards work/logs \
    work/frozen_config.yaml work/freeze_log.jsonl work/*.log 2>/dev/null
ls -lh matter_results.tar.gz
```
데스크탑 PowerShell에서:
```powershell
scp 아이디@서버주소:~/matter/matter_results.tar.gz "C:\Users\강혜진\Downloads\"
```
이 파일을 주면 표·그림·보고서 수치를 여기서 정리한다.

---

## 자주 나는 문제

| 증상 | 해결 |
|---|---|
| `CUDA out of memory` | 다른 프로세스 확인 `nvidia-smi`. 02b 기본 배치 8 (더 나면 `--batch-size 4`). 추출은 GPU당 프로세스 1개만. 03/04에서 나면 `export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 후 다시 |
| SAM 3.1 `403` / `gated` | HF에서 `facebook/sam3.1` 접근 승인 확인 → `hf auth login` 다시 |
| `ModuleNotFoundError` | `conda activate matter` 를 안 한 것. 새 터미널마다 필요 |
| `index.pkl` 없음 | 1·2단계(01_build_index)를 먼저 |
| `frozen settings` 거부 | 전체 추출 후 설정을 바꾼 것. 되돌리거나 `--allow-change --note "이유"` |
| SSH 끊김 | `tmux attach -t matter` |
| 코드 수정본 받기 | `cd ~/matter && git pull` (이미 끝난 추출 결과는 그대로 남음) |
| `No module named 'pkg_resources'` / `'einops'` 등 (sam3) | `pip install -r requirements.txt` 다시 (SAM 3 보조 패키지 목록 반영됨) |
| `torch was replaced` | requirements 설치 중 torch가 바뀐 것. `env/setup.sh` 다시 실행 |
