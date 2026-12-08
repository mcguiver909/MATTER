# 외부 판정기 (사전 등록 10.4절) — 금요일 설치·점검, 월요일 test

VideoCon-Physics(VideoPhy)와 VideoPhy-2 판정기를 같은 test 영상에 돌려 외부 기준선으로 씁니다.
**matter 환경과 완전히 분리된 환경(`vphy`)**에서 돌립니다. 실패해도 주 체인(M0–M4, E5)에는 영향이 없습니다.

## 1. 금요일 설치 (체인을 건 뒤, 다른 tmux 창에서)

모든 파일은 `~/ghj/ext` 안에만 둡니다. Hugging Face 로그인은 쓰지 않습니다(공개 체크포인트).

```bash
mkdir -p ~/ghj/ext/ckpt && cd ~/ghj/ext
git clone https://github.com/Hritikbansal/videophy.git
conda create -n vphy python=3.10 -y
conda run -n vphy pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
conda run -n vphy pip install transformers==4.28.1 peft==0.3.0 einops icecream sentencepiece opencv-python decord pandas tqdm accelerate
cd ~/ghj/ext/ckpt
git lfs install
git clone https://huggingface.co/videophysics/videocon_physics
git clone https://huggingface.co/videophysics/videophy_2_auto
du -sh ~/ghj/ext/ckpt/*
```

체크포인트는 각각 십몇 GB입니다. 받는 데 시간이 걸릴 수 있습니다.

## 2. 금요일 점검 (val 영상 20개)

```bash
cd ~/ghj/matter
export S="--set paths.videos=... paths.metadata=..."      # 늘 쓰던 S
GPU=1 bash scripts/run_external.sh dev 2>&1 | tee -a work/external_dev.log
```

- 끝에 `check.json`이 출력됩니다. `ok: true`인 판정기만 `work/external/ready_<이름>` 파일이 생기고, 월요일 test에 연결됩니다.
- 판정기별 로그: `work/external/val/<이름>.log` (영상당 시간, `peak GPU memory`)
- 실패한 판정기는 로그의 실패 지점과 함께 "실행하지 못함"으로 보고합니다.

## 3. 월요일 test (주 체인 `run_chain.sh mon`이 끝난 뒤)

```bash
GPU=1 bash scripts/run_external.sh test 2>&1 | tee -a work/external_test.log
```

결과: `work/external/test/results.json`(E1–E4 AUROC, VideoPhy-2 규칙 판정 가능률·민감도·특이도), `per_video.csv`.

## 고정한 것 (사전 등록 10.4절)

- 공개 설정 그대로: 영상 전체에서 32프레임. VideoCon-Physics의 batch size만 메모리 때문에 2(결과에는 영향 없음).
- VideoPhy-2 규칙 문구 3개와 적용 방식은 `scripts/28_external_judges.py`의 `RULES`, `rule_kinds`.
- 공개 코드는 읽지 못한 답을 0(위반)으로 바꾸므로, `tools/videophy2_rule_raw.py`가 원문 답을 저장하고 파싱 실패를 따로 셉니다.
