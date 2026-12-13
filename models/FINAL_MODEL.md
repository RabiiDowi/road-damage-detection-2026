# Final deployed model (promoted 11 Dec 2026)

| | |
|---|---|
| Deployed model | **YOLO11s, 640 px**, trained on RDD2022 Czech + India + Japan + United States, with repeat-factor sampling (Kaggle run `C1_us640_11s_rfs_s1`) |
| File | `models/yolo11s_rdd_expanded640.pt` (19.19 MB, 9.43 M parameters, 21.7 GFLOPs at 640 px) |
| SHA-256 | `6aac96cbc31ee8a7c8b81f4093a942e768f0e70ee163b5b8ce99fa8563cc6de2` |
| Calibration sidecar | `models/yolo11s_rdd_expanded640.calibration.json` |
| Configured in | `ml/configs/config.yaml` → `model.default_weights` |
| Selection | Highest val_b2 mAP50 (0.613) among all candidates. val_b2 = Czech+India+Japan+US validation (2,544 images). Test sets and China MotorBike were never used for this selection (earlier Session 1–2 recipe decisions did look at test results; see the report, §3). See `outputs/evaluation/kaggle_session4/SESSION4_REPORT.md`. |
| Training | 16,002 samples/epoch (12,793 unique images, RFS t = 0.5), batch 16, cosine LR, patience 20, 2× T4 GPUs (Kaggle free tier). Early-stopped at 63 epochs; best epoch 43. |
| Inference | 640 px, NMS IoU 0.5, conf 0.25 for every class |
| Pooled held-out test (CI+Japan+US, 2,448 images) | mAP50 0.605 · mAP50:95 0.299 · at the operating point P 0.631, R 0.584, F1 0.607 |
| Unseen country (China MotorBike, 1,977 images) | mAP50 0.265 · P 0.529 · R 0.233 · F1 0.323 |
| Seed variability | 2 seeds of the same recipe: test mAP50 SD ≤ 0.006 in-domain |
| Results tables | `outputs/evaluation/final_model/FINAL_RESULTS_TABLES.md` |
| Latency / size | `outputs/evaluation/final_model/latency.json` |

**Calibration sidecar:**
- **What it holds:** the per-class confidence thresholds and per-class Platt maps (raw score → probability that the detection is correct).
- **How it was fitted:** on val_b2 only, and selected by 5-fold grouped CV (lowest Brier score).
- **Safety check:** the backend applies it only when its SHA-256 matches the loaded weights.
- **Display:** the app shows the calibrated confidence and keeps `raw_confidence` alongside.
- **Effect on test:** ECE falls from 0.137 to 0.013 on the pooled in-domain test.
- **Detection performance:** unchanged, because the map is monotone within each class.

**Thresholds:**
- Per-class F1-optimal thresholds were fitted on validation, but gave no out-of-fold gain over 0.25.
- 0.25 is therefore kept for every class.
- `needs_verification` is raised when the calibrated confidence is below 0.50.

The previous deployed model and the baseline are kept unchanged below as comparison points.

## Previous deployed model (promoted 10 Dec 2026, replaced 11 Dec 2026)

| | |
|---|---|
| Deployed model | **YOLO11n, full640 recipe**: fine-tuned on an enlarged RDD2022 Czech + India training set |
| File | `models/yolo11n_rdd_full640.pt` (5.51 MB, 2.61 M parameters) |
| SHA-256 | `cf6ec9861ec9177a96c2883705a2f55519bf6f048c5b1daf8e8af77646c9cecb` |
| Configured in | `ml/configs/config.yaml` → `model.default_weights`. The backend, CLI, evaluation scripts and tests all read it from there; the `MODEL_PATH` env var overrides it. |
| Inference | 640 px, conf 0.25, NMS IoU 0.5 (`inference` section of the same file) |
| Training | 3,301 train images, with repeat-factor sampling (t = 0.5, 4,093 samples per epoch). 640 px, batch 8 (nominal 64), 60 epochs, patience 15, cosine LR, AdamW lr0 0.00125, MPS (Apple M1), AMP off, seed 42. Best epoch 51. ≈ 289 min, paused once after epoch 43 and resumed from `last.pt`. |
| Val / test sets | Byte-identical to the baseline's (450 / 452 images) |
| Test metrics | mAP@50 0.417 · mAP@50:95 0.160 · at conf 0.25: P 0.562, R 0.390, F1 0.460 (`outputs/evaluation/yolo11n_rdd_full640/metrics.json`) |
| Training run | `outputs/experiments/full640/` (run, logs, smoke test); experiment description in `ml/experiments/full640/README.md` |

## Baseline (kept as the documented comparison point)

| | |
|---|---|
| File | `models/yolo11n_rdd.pt` (5.49 MB), SHA-256 `6683a6965603c48f43b0bab15a70af442aa4efffaaab4689c47252424f90c84f` |
| Recipe | 2,098 train images, 512 px, batch 16, 25 epochs, no oversampling, ≈ 57 min |
| Test metrics | mAP@50 0.343 · mAP@50:95 0.133 · at conf 0.25: P 0.559, R 0.268, F1 0.362 (`outputs/evaluation/yolo11n_rdd/`) |
| Reproduce | `ROADDAMAGE_CONFIG_DIR=ml/experiments/baseline512 python ml/<script>.py`. This frozen config is the exact pre-promotion config. |
| Archived outputs | `outputs/baseline_yolo11n/` (predictions, explanations, demo database) and `presentation/figures/baseline/` |

Second comparison model, not deployed: `models/yolo11s_rdd.pt` (19.16 MB, SHA-256 `87c4c0b77c8d9c4077062d319377db9ebced34ab09d510314ae8fec2330be04a`), test mAP@50 0.327.

`yolo11n.pt` / `yolo11s.pt` are the unmodified COCO-pretrained Ultralytics starting weights.

**What the comparison can and cannot claim.** The final model differs from the baseline in four ways at once: more training data, 640 px, 60 instead of 25 epochs, and oversampling of rare classes. The gain is clearly beyond test-sampling noise: an exact-convention paired bootstrap over 25-frame groups gives a mAP@50 difference of +0.074, 95% CI [+0.043, +0.110] (`outputs/evaluation/audit/bootstrap_exact.json`; the earlier +0.09 estimate is superseded, see `docs/AUDIT_RESPONSE.md`). But it cannot be attributed to any single change. Training-seed variance was not measured (one run per recipe), and the test split is a within-dataset (Czech + India) hold-out, not a cross-country test. The deployed confidence threshold (0.25) is the untuned default; scores are under-confident (test ECE 0.12). Checkpoint = epoch with best validation mAP@50:95 (epoch 51).

Verify the files have not changed:

```bash
shasum -a 256 models/yolo11n_rdd_full640.pt models/yolo11n_rdd.pt
```
