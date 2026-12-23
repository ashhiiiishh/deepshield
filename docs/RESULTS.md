# DeepShield: Results and Limitations

All numbers below come from `eval/results/*.json`. Nothing is hand-edited. Where a number
was not measured, this document says so.

## 1. What was built

A local Streamlit application for deepfake and synthetic-media forensics:

- **Image scan:** verdict (REAL / LIKELY AI-GENERATED / DEEPFAKE / UNCERTAIN), confidence,
  device, processing time, evidence summary, reliability panel, metadata panel.
- **Face-swap branch:** face crops (OpenCV YuNet) scored by a ViT+CNN hybrid trained on DeepFakeFace.
- **Whole-image AI-generated branch:** EfficientNet-B0 fine-tuned on normalized GenImage data.
- **Video scan:** frames sampled and scored, aggregated into one verdict, with ffprobe metadata.
- **Metadata:** camera, model, software, dates, GPS (with map link when present), C2PA presence.
- **Accounts and history:** bcrypt login, User/Admin roles, SQLite scan log, dashboard, CSV export.

Hardware: RTX 5060 Laptop (8 GB), PyTorch 2.11 + CUDA 12.8, fp16 inference.

## 2. Data and evaluation design

| Role | Dataset | Notes |
|---|---|---|
| Training / validation / benchmark test | Tiny GenImage (Hugging Face mirror) | split by SHA256 of the source file |
| External (unseen generators) | Synthbuster, official Zenodo MD5 verified | 9 generators; real side is 200 RAISE-1k photos |
| Face-swap training | DeepFakeFace (wiki real vs InsightFace / inpainting fakes) | one family of swap tools |

Controls: split leakage check, format-only and geometry-only probes, five preprocessing
variants compared, thresholds tuned on validation only, external set never used for tuning.

## 3. Whole-image AI-generated detection (headline: `canonical224`)

| Split | n | Accuracy | ROC-AUC |
|---|---|---|---|
| Validation (GenImage) | 5,140 | 0.814 | 0.892 |
| Benchmark test (GenImage) | 5,353 | 0.808 | 0.889 |
| External (Synthbuster + RAISE real) | 2,800 | 0.552 | 0.692 |

External detail: fake recall 0.537, false-positive rate 0.255 on real photos. The real side
is only 200 images, so the false-positive estimate is rough.

**Generalization gap: about 0.81 accuracy on the benchmark versus about 0.55 on unseen
generators.** The model learns generator-specific artifacts of the training generators and
transfers poorly to newer ones.

### External fake recall by generator (threshold 0.4589, tuned on validation)

| Generator | Recall | Note |
|---|---|---|
| GLIDE | 0.89 | |
| Stable Diffusion 1.4 / 1.3 / 2 / XL | 0.63 / 0.62 / 0.60 / 0.62 | SD 1.3, 1.4 overlap with GenImage |
| DALL-E 2 / DALL-E 3 | 0.59 / 0.54 | |
| Midjourney v5 | 0.43 | overlaps with GenImage |
| Firefly | 0.37 | |
| FLUX dev / schnell | 0.47 / 0.45 | bonus slice, not part of Synthbuster |
| Imagen 3 | 0.33 | bonus slice |
| SD 3 medium | 0.47 | bonus slice |

Newer commercial generators (Firefly, Imagen 3, FLUX) are caught least often.

### Comparison with pretrained detectors (same data, same normalization)

| Model | Val acc | Val AUC | External AUC |
|---|---|---|---|
| EfficientNet-B0 fine-tuned (ours) | 0.814 | 0.892 | 0.692 |
| SigLIP AI-vs-human (pretrained) | 0.582 | 0.610 | 0.654 |
| Swin UMM (pretrained) | 0.562 | 0.580 | 0.610 |
| Swin SMOGY (pretrained) | 0.584 | 0.572 | 0.750* |

\* Swin SMOGY's external AUC is the highest, but its tuned threshold fails there (flags
nearly everything as fake), so its accuracy is not usable. Pretrained detectors were close to
chance on our benchmark, which motivated fine-tuning.

### Dataset confound (not accuracy)

The `letterbox` variant reached 0.964 validation accuracy. That is a **geometry/padding
shortcut**: a probe using only source geometry reached 0.974 AUC. On external data the same
model fell to 0.451 accuracy. It is excluded from every headline number.

## 4. Face-swap branch (ViT + CNN hybrid on DeepFakeFace face crops)

| Split | n | Accuracy | ROC-AUC |
|---|---|---|---|
| Validation | 360 | 0.836 | 0.889 |

Limits: only a validation score was recorded (no separate held-out test result), n is small,
and the data covers a single family of swap tools. Treat this as an in-distribution result.
Performance on other face-swap methods (FaceForensics++, Celeb-DF) was not measured.
Branch fusion weights (face 0.60, whole-image 0.40) are configured defaults; confirm in
`config.py` whether they were tuned on validation before presenting them as tuned.

## 5. Video

Frames are sampled at a fixed rate, scored per frame and aggregated. The pipeline passes
smoke tests on sample videos. **No quantitative video accuracy was measured.**

## 6. Robustness

See `eval/results/robustness_finetuned_canonical224_*.json` (JPEG quality 30-90, resize
0.5x / 0.75x, social-media re-save) and the Model Evaluation page. Detection degrades
strongly after downscaling; quote the numbers directly from that file.

## 7. Limitations

- Whole-image detection does not generalize well to generators it was not trained on.
- The external real set is small (200 images); false-positive rates are approximate.
- Face-swap results are in-distribution on one dataset; no cross-dataset test.
- Metadata is supporting evidence only; platforms strip it, and absence proves nothing.
- Verdicts are probabilistic and can be wrong; the UI shows measured reliability beside them.
- Video accuracy is unmeasured.

## 8. Future work

- Train on more recent generators and re-measure on held-out generators.
- Add FaceForensics++ and Celeb-DF for cross-dataset face-swap evaluation.
- Stronger foundation-model features (e.g. CLIP-based probes), which are reported to
  generalize better to unseen generators; measure rather than assume.
- Tune branch fusion weights on a validation set and add temporal modelling for video.
