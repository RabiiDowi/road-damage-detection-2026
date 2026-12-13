# Session 4 report: final training session

*11 Dec 2026.*

**Method:**
- Local MPS evaluation with greedy IoU ≥ 0.5 matching.
- Operating point conf 0.25 / NMS 0.5; mAP at conf 0.001.
- Paired 25-frame-group bootstrap: B = 1000 for validation, B = 2000 for tests.
- **China MotorBike (`test_unseen_cm`) is reported only.** It was not used for any decision.

## 1. Runs

| Run | Model | Epochs (early stop) | GPU time |
|---|---|---|---|
| C1 s1 | YOLO11s 640 px, expanded data, RFS | 63 (best 43) | 5.1 h |
| B3 s0 | YOLO11n 768 px, expanded data, RFS | 75 (best 55) | 5.6 h |

- Both runs completed with no errors.
- Weights are in `outputs/kaggle/rdd-auto/latest-20261211-161427/`.
- GPU quota used: 23.95 h of 30; 6.05 h left. No paid compute was used.

## 2. Final model selection (pre-registered rule: val_b2 mAP50; tie-breakers if the gap is < 0.005)

| Model | val_b2 mAP50 | mAP50-95 | P | R | F1 |
|---|---|---|---|---|---|
| **C1 s1 (YOLO11s 640)** | **0.613** | **0.304** | 0.63 | 0.59 | **0.609** |
| C1 s0 (YOLO11s 640) | 0.606 | 0.301 | 0.63 | 0.58 | 0.603 |
| B3 s0 (YOLO11n 768) | 0.604 | 0.296 | 0.64 | 0.57 | 0.600 |
| B2 s0 / s1 (YOLO11n 640) | 0.593 / 0.592 | 0.291 / 0.293 | 0.64 | 0.55 | 0.592 |
| B1 (3 seeds, without US) | 0.539–0.544 | 0.25 | 0.62–0.66 | 0.45–0.49 | 0.54–0.55 |
| Deployed (full640) | 0.195 | 0.072 | 0.35 | 0.24 | 0.28 |

### Validation bootstrap (95% CI)

| Comparison | Difference | Significant? |
|---|---|---|
| C1 s1 − C1 s0 | +0.006 [−0.004, +0.016] | No; the seeds agree |
| B3 (768) − B2 (640), YOLO11n | +0.011 [+0.001, +0.019] | Yes, but small |
| C1 s1 − B3 | +0.009 [−0.001, +0.020] | Borderline |
| C1 s1 − deployed | +0.418 [+0.393, +0.441] | Yes |

### Selected final model: `C1_us640_11s_rfs_s1` (YOLO11s, 640 px)

- It has the highest val_b2 mAP50.
- At the configuration level, the YOLO11s 2-seed mean (0.610) beats B3 (0.604) by more than the 0.005 tie margin.
- **Bias note:** picking the better of two seeds on val_b2 is slightly optimistic, because val_b2 was also used for checkpoint selection. For that reason the test results below are reported for both seeds.

## 3. Held-out test results

| Test | Metric | C1 2-seed mean ± SD | C1 s1 (selected) | B3 768 | B2 2-seed mean | Deployed |
|---|---|---|---|---|---|---|
| Czech+India | mAP50 | 0.495 ± 0.001 | 0.490 | 0.505 | 0.491 | ~0.417 |
| | mAP50-95 | 0.197 | 0.196 | 0.202 | 0.194 | |
| | P / R / F1 | 0.61 / 0.45 / 0.52 | 0.59 / 0.46 / 0.52 | 0.62 / 0.43 / 0.51 | 0.64 / 0.41 / 0.50 | |
| | Transverse AP50 | 0.390 ± 0.002 | 0.385 | 0.383 | 0.377 | |
| Japan | mAP50 | 0.568 ± 0.005 | 0.565 | 0.559 | 0.549 | |
| | mAP50-95 | 0.270 | 0.269 | 0.263 | 0.260 | |
| | F1 | 0.569 | 0.567 | 0.563 | 0.549 | |
| | Transverse AP50 | 0.474 ± 0.002 | 0.476 | 0.465 | 0.464 | |
| US | mAP50 | 0.633 ± 0.006 | 0.629 | 0.601 | 0.596 | |
| | mAP50-95 | 0.366 ± 0.019 | 0.352 | 0.339 | 0.339 | |
| | P / R / F1 | 0.64 / 0.74 / 0.69 | 0.64 / 0.74 / 0.69 | 0.65 / 0.72 / 0.68 | 0.64 / 0.71 / 0.68 | |
| | Transverse AP50 | 0.661 ± 0.012 | 0.669 | 0.653 | 0.644 | |
| China MotorBike (unseen) | mAP50 | 0.277 ± 0.019 | 0.264 | 0.251 | 0.251 | 0.033 |
| | Recall | 0.23 | 0.23 | 0.21 | 0.19 | 0.06 |

### Test bootstrap (95% CI, mAP50)

| Comparison | Czech+India | Japan | US | China MotorBike |
|---|---|---|---|---|
| C1 s1 − C1 s0 | −0.008 [−0.034, +0.020] | −0.007 [−0.019, +0.006] | −0.008 [−0.044, +0.034] | −0.026 [−0.038, −0.013] |
| B3 768 − B2 640 | +0.008 (n.s.) | +0.013 [+0.000, +0.025] | −0.004 (n.s.) | −0.012 [−0.025, −0.002] |
| C1 s1 − B3 | −0.015 (n.s.) | +0.005 (n.s.) | +0.028 (n.s.) | +0.013 [+0.002, +0.026] |
| C1 s1 − deployed | +0.073 [+0.037, +0.112] | +0.441 | +0.467 | +0.231 |

**Interpretation:**
- **YOLO11s is reproducible across seeds.** In-domain test mAP50 SD is ≤ 0.006, and no in-domain seed difference is significant.
- **C1 s1 is a little weaker than C1 s0 on the unseen country** (−0.026). This was seen after selection and, per protocol, does not change it. It is reported as seed variability in out-of-domain generalisation.
- **768 px gives YOLO11n a small gain** on validation and Japan, and is neutral elsewhere. It does not overtake YOLO11s overall.
- **YOLO11s at 640 is preferred** over YOLO11n at 768: similar or better accuracy, and no 768-px inference cost. HiResCAM is compatible with both.

## 4. Confidence and calibration (raw scores, before calibration)

| Test | Model | TP mean / median | FP mean / median | % TP ≥ 0.5 / 0.6 / 0.7 / 0.8 | Precision at ≥ 0.5 / ≥ 0.7 | ECE |
|---|---|---|---|---|---|---|
| Czech+India | C1 s1 | 0.50 / 0.49 | 0.40 / 0.38 | 50 / 30 / 15 / 1 | 0.78 / 0.87 | 0.126 |
| Czech+India | B3 | 0.49 / 0.47 | 0.39 / 0.36 | 45 / 29 / 11 / 2 | 0.80 / 0.91 | 0.163 |
| Japan | C1 s1 | 0.54 / 0.54 | 0.41 / 0.38 | 59 / 41 / 21 / 3 | 0.82 / 0.95 | 0.141 |
| Japan | B3 | 0.53 / 0.53 | 0.39 / 0.37 | 54 / 39 / 20 / 5 | 0.83 / 0.96 | 0.151 |
| US | C1 s1 | 0.55 / 0.57 | 0.42 / 0.38 | 62 / 43 / 20 / 4 | 0.81 / 0.92 | 0.137 |
| US | B3 | 0.54 / 0.55 | 0.40 / 0.37 | 58 / 39 / 19 / 5 | 0.83 / 0.94 | 0.154 |
| China MotorBike | C1 s1 | 0.45 / 0.42 | 0.40 / 0.36 | 34 / 19 / 8 / 1 | 0.67 / 0.83 | 0.106 |
| China MotorBike | B3 | 0.45 / 0.43 | 0.40 / 0.37 | 34 / 14 / 4 / 1 | 0.60 / 0.69 | 0.049 |

The selected model's median confidence for correct transverse-crack detections is 0.39 on Czech+India, 0.45 on Japan, 0.50 on US and 0.38 on China MotorBike.

![reliability](reliability.png)

**Calibration findings:**
- **C1 s1 has the best-calibrated raw scores of all candidates in-domain** (ECE 0.13–0.14), but it is still under-confident: detections scoring ≥ 0.5 are correct about 78–82% of the time.
- **Overlap:** TP and FP scores still overlap (FP median about 0.38 vs TP about 0.49–0.57).
- **Next step (12 Dec):** fit calibration on val_b2 only (temperature or isotonic, global vs per-class), then choose the operating threshold on val_b2.

## 5. Next steps (12 Dec, no further training)

1. Calibration and threshold selection for C1 s1, using val_b2 only.
2. Final held-out test evaluation with calibrated scores and the chosen threshold.
3. HiResCAM / XAI re-run with the corrected implementation.
4. Severity and recommendation checks.
5. App integration. The deployed model is unchanged until this step.
6. All backend, frontend and ML tests.
