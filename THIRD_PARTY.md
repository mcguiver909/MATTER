# Third-party models, code and data

None of the weights or data below are included in this repository; they are downloaded on the run server.
Check each licence before redistributing anything derived from them.

| Component | Source | Licence (verify at source) | Use here |
|---|---|---|---|
| SAM 3 / 3.1 | facebookresearch/sam3 @ 31cb7e6, `facebook/sam3.1` (gated) | SAM License | frozen video segmentation / tracking |
| MoGe-3 | microsoft/MoGe @ 74fbce0, `Ruicheng/moge-3-vitl` | MIT (code); check model card | frozen monocular point maps |
| FlexGEMM, utils3d | dependencies of MoGe | see their repositories | MoGe-3 backend |
| RAFT (large) | torchvision.models.optical_flow | BSD-3-Clause (torchvision) | frozen optical flow |
| DINOv2-small | `facebook/dinov2-small` | Apache-2.0 | frozen re-identification features |
| CLIP ViT-B/32 | `openai/clip-vit-base-patch32` | MIT | frozen material fallback / text features |
| VideoMAE-B | `MCG-NJU/videomae-base` | CC BY-NC 4.0 | starting point M0, fine-tuned (non-commercial only) |
| PVBench | commit 2fe76a9 | MIT; the repository also carries a patent notice — read it before reuse | logic of the R-pvb baseline (R09, R21) re-implemented in `matter/engine/rules.py` |
| Qwen3-8B | `Qwen/Qwen3-8B` | Apache-2.0 | label extraction from expert explanations (scripts/02b) |
| spaCy en_core_web_sm | explosion/spacy-models | MIT | optional caption noun chunks |
| SheetJS (xlsx 0.18.5) | inlined in tools/review_viewer.html | Apache-2.0 | reading / writing review sheets in the browser |
| Physion-Eval | PhysionLabs | dataset terms | evaluation data; not redistributed |
