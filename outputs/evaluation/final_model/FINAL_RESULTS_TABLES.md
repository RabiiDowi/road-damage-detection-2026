# Final model: consolidated results

**Model:** YOLO11s at 640 px (`models/yolo11s_rdd_expanded640.pt`, run `C1_us640_11s_rfs_s1`).
- Trained on Czech+India+Japan+US with repeat-factor sampling.
- Selected on validation only.

**Held-out test set:** pooled Czech+India+Japan+US test sets (2,448 images).
- Precision, recall, F1 and TP/FP/FN are counted directly over all pooled detections and ground truths.
- AP is computed from the pooled predictions (Ultralytics convention: conf 0.001, NMS 0.6).
- No country-level averaging is used anywhere.

**Unseen-domain evaluation:** China MotorBike (1,977 images) is reported separately. It was never used for training, validation, calibration, threshold choice or final model selection.

**Test-set use (disclosure):** the earlier Session 1–2 recipe decisions (keep RFS, add Japan and US data) were informed by test-set results, with China MotorBike scores visible at the time. All final choices (model, seed, calibration, thresholds) used `val_b2` only. The in-domain test numbers should therefore be read as slightly optimistic.

**Matching:**
- A detection is correct (TP) if it matches an unmatched ground-truth box of the same class with IoU ≥ 0.5 (greedy, highest confidence first).
- The app's post-processing is used: 640 px, NMS IoU 0.5.

**Confidence intervals:** 95% CIs come from a bootstrap over 25-frame image groups (B = 1,000).

## 1. Detection performance at the final operating point (conf 0.25, all classes)

This table shows how well the model finds each damage type. Calibration does **not** change any number in it.

| Damage type | GT instances | TP | FP | FN | Precision | Recall | F1 (95% CI) | AP50 | AP50:95 |
|---|---|---|---|---|---|---|---|---|---|
| Longitudinal crack | 1,877 | 1,189 | 706 | 688 | 0.627 | 0.633 | 0.630 [0.603, 0.653] | 0.664 | 0.365 |
| Transverse crack | 1,169 | 623 | 418 | 546 | 0.598 | 0.533 | 0.564 [0.529, 0.595] | 0.559 | 0.256 |
| Alligator crack | 1,156 | 724 | 316 | 432 | 0.696 | 0.626 | 0.659 [0.634, 0.686] | 0.702 | 0.354 |
| Pothole | 646 | 297 | 216 | 349 | 0.579 | 0.460 | 0.513 [0.472, 0.551] | 0.495 | 0.222 |
| **Overall** | 4,848 | 2,833 | 1,656 | 2,015 | 0.631 | 0.584 | 0.607 [0.588, 0.623] | 0.605 (mAP) | 0.299 |

## 2. Confidence: raw vs calibrated (same detections as Table 1)

**Raw confidence** is the YOLO score.

**Calibrated confidence** is the estimated probability that a detection is correct.
- It comes from a per-class Platt map fitted on validation only.
- Calibration is monotone within each class, so it changes what the app *displays*, not which defects are detected or missed.
- ECE is the expected calibration error over 10 equal-width bins; lower is better.

| Damage type | Detections | Raw conf. mean / median | Calibrated conf. mean / median | Calibrated conf. of correct detections (mean) | Observed precision | ECE raw → calibrated |
|---|---|---|---|---|---|---|
| Longitudinal crack | 1,895 | 0.499 / 0.489 | 0.621 / 0.629 | 0.672 | 0.627 | 0.128 → 0.017 |
| Transverse crack | 1,041 | 0.439 / 0.421 | 0.595 / 0.591 | 0.639 | 0.598 | 0.160 → 0.023 |
| Alligator crack | 1,040 | 0.544 / 0.553 | 0.712 / 0.752 | 0.758 | 0.696 | 0.152 → 0.038 |
| Pothole | 513 | 0.487 / 0.460 | 0.594 / 0.579 | 0.659 | 0.579 | 0.103 → 0.064 |
| **Overall** | 4,489 | 0.494 / 0.479 | 0.633 / 0.637 | 0.685 | 0.631 | 0.137 → 0.013 |

**Reading:**
- Raw scores **under-state** reliability. For example, transverse-crack detections score 0.44 on average, but 60% of them are correct.
- After calibration the displayed confidence matches the observed precision for every class (ECE ≤ 0.06).

## 3. Threshold optimisation: before vs after (detection performance)

**How the thresholds were chosen:**
- All thresholds were fitted on validation (val_b2) only.
- Variants were compared by 5-fold grouped cross-validation inside validation (out-of-fold F1):
  - default 0.25: 0.6088;
  - global optimum: 0.6073;
  - per-class optimum: 0.6080.
- Tuning did **not** improve on the default out-of-fold, so **0.25 is kept for all classes**. In other words, 0.25 is already F1-optimal for this model.
- Disclosure: the default was added as an explicit candidate after the validation CV results were seen. The test results played no part in that decision.
- The tuned candidate and a precision-targeted point are shown for transparency.
- Thresholds were not raised to hide weak predictions. The precision ≥ 0.70 point is **not deployed**; it shows what higher precision would cost in recall.

| Operating point | Thresholds (long / trans / allig / pothole) | TP | FP | FN | Precision (95% CI) | Recall (95% CI) | F1 (95% CI) |
|---|---|---|---|---|---|---|---|
| Default 0.25 (before) | 0.25 / 0.25 / 0.25 / 0.25 | 2,833 | 1,656 | 2,015 | 0.631 [0.618, 0.645] | 0.584 [0.555, 0.610] | 0.607 [0.588, 0.623] |
| Val-optimised per-class F1 (after) | 0.25 / 0.28 / 0.25 / 0.18 | 2,829 | 1,662 | 2,019 | 0.630 [0.616, 0.645] | 0.584 [0.556, 0.607] | 0.606 [0.587, 0.622] |
| Supplementary: precision ≥ 0.70 on val | 0.35 / 0.36 / 0.25 / 0.38 | 2,448 | 1,066 | 2,400 | 0.697 [0.680, 0.712] | 0.505 [0.479, 0.528] | 0.586 [0.564, 0.604] |

Per class (P / R / F1):

| Damage type | Default 0.25 | Val-optimised (after) | Precision ≥ 0.70 target |
|---|---|---|---|
| Longitudinal crack | 0.627 / 0.633 / 0.630 @ 0.25 | 0.627 / 0.633 / 0.630 @ 0.25 | 0.694 / 0.534 / 0.604 @ 0.35 |
| Transverse crack | 0.598 / 0.533 / 0.564 @ 0.25 | 0.625 / 0.497 / 0.554 @ 0.28 | 0.704 / 0.407 / 0.516 @ 0.36 |
| Alligator crack | 0.696 / 0.626 / 0.659 @ 0.25 | 0.696 / 0.626 / 0.659 @ 0.25 | 0.696 / 0.626 / 0.659 @ 0.25 |
| Pothole | 0.579 / 0.460 / 0.513 @ 0.25 | 0.535 / 0.519 / 0.527 @ 0.18 | 0.694 / 0.379 / 0.490 @ 0.38 |
| **Overall** | 0.631 / 0.584 / 0.607 | 0.630 / 0.584 / 0.606 | 0.697 / 0.505 / 0.586 |

## 4. Unseen-domain generalisation: China MotorBike (never used for fitting or final selection)

| Damage type | GT instances | TP | FP | FN | Precision | Recall | F1 (95% CI) | AP50 | AP50:95 |
|---|---|---|---|---|---|---|---|---|---|
| Longitudinal crack | 2,678 | 525 | 415 | 2,153 | 0.559 | 0.196 | 0.290 [0.270, 0.309] | 0.282 | 0.103 |
| Transverse crack | 1,096 | 241 | 253 | 855 | 0.488 | 0.220 | 0.303 [0.271, 0.336] | 0.291 | 0.089 |
| Alligator crack | 641 | 290 | 130 | 351 | 0.690 | 0.452 | 0.547 [0.507, 0.582] | 0.431 | 0.222 |
| Pothole | 235 | 27 | 165 | 208 | 0.141 | 0.115 | 0.126 [0.085, 0.170] | 0.054 | 0.010 |
| **Overall** | 4,650 | 1,083 | 963 | 3,567 | 0.529 | 0.233 | 0.323 [0.307, 0.340] | 0.265 (mAP) | 0.106 |

| Damage type | Detections | Raw conf. mean / median | Calibrated conf. mean / median | Calibrated conf. of correct detections (mean) | Observed precision | ECE raw → calibrated |
|---|---|---|---|---|---|---|
| Longitudinal crack | 940 | 0.413 / 0.384 | 0.526 / 0.500 | 0.534 | 0.559 | 0.151 → 0.109 |
| Transverse crack | 494 | 0.385 / 0.360 | 0.533 / 0.510 | 0.555 | 0.488 | 0.104 → 0.056 |
| Alligator crack | 420 | 0.499 / 0.484 | 0.670 / 0.680 | 0.723 | 0.690 | 0.191 → 0.077 |
| Pothole | 192 | 0.430 / 0.390 | 0.535 / 0.502 | 0.605 | 0.141 | 0.289 → 0.394 |
| **Overall** | 2,046 | 0.425 / 0.392 | 0.558 / 0.529 | 0.591 | 0.529 | 0.106 → 0.052 |

| Operating point | Thresholds (long / trans / allig / pothole) | TP | FP | FN | Precision (95% CI) | Recall (95% CI) | F1 (95% CI) |
|---|---|---|---|---|---|---|---|
| Default 0.25 (before) | 0.25 / 0.25 / 0.25 / 0.25 | 1,083 | 963 | 3,567 | 0.529 [0.507, 0.553] | 0.233 [0.219, 0.246] | 0.323 [0.307, 0.340] |
| Val-optimised per-class F1 (after) | 0.25 / 0.28 / 0.25 / 0.18 | 1,062 | 985 | 3,588 | 0.519 [0.498, 0.541] | 0.228 [0.215, 0.242] | 0.317 [0.301, 0.333] |
| Supplementary: precision ≥ 0.70 on val | 0.35 / 0.36 / 0.25 / 0.38 | 789 | 569 | 3,861 | 0.581 [0.552, 0.611] | 0.170 [0.157, 0.182] | 0.263 [0.245, 0.280] |

Per class (P / R / F1):

| Damage type | Default 0.25 | Val-optimised (after) | Precision ≥ 0.70 target |
|---|---|---|---|
| Longitudinal crack | 0.559 / 0.196 / 0.290 @ 0.25 | 0.559 / 0.196 / 0.290 @ 0.25 | 0.581 / 0.128 / 0.209 @ 0.35 |
| Transverse crack | 0.488 / 0.220 / 0.303 @ 0.25 | 0.524 / 0.197 / 0.286 @ 0.28 | 0.559 / 0.126 / 0.206 @ 0.36 |
| Alligator crack | 0.690 / 0.452 / 0.547 @ 0.25 | 0.690 / 0.452 / 0.547 @ 0.25 | 0.690 / 0.452 / 0.547 @ 0.25 |
| Pothole | 0.141 / 0.115 / 0.126 @ 0.25 | 0.113 / 0.132 / 0.122 @ 0.18 | 0.186 / 0.081 / 0.113 @ 0.38 |
| **Overall** | 0.529 / 0.233 / 0.323 | 0.519 / 0.228 / 0.317 | 0.581 / 0.170 / 0.263 |

**Reading:**
- Out of domain, recall drops sharply (0.23 vs 0.58), mainly because cracks are missed. Precision falls less (0.53 vs 0.63).
- Pothole precision collapses (0.14): most pothole detections on China MotorBike are false positives.
- Calibration still roughly halves the overall ECE out of domain, but **not for potholes**, where the calibrated scores remain over-confident. The calibration was fitted in-domain and does not transfer for that class.

## 5. Calibration method selection (validation, 5-fold grouped CV, detections with score ≥ 0.05)

| Method | Brier score (lower is better) | ECE |
|---|---|---|
| Raw scores | 0.1599 | 0.0738 |
| Global Platt | 0.1515 | 0.0223 |
| **Per-class Platt (chosen: lowest cross-validated Brier score, criterion fixed before fitting)** | 0.1515 | 0.0198 |
| Per-class isotonic | 0.1520 | 0.0089 |

## 6. Reference only: per-country results at the final operating point (not used for any decision)

| Test set | Images | GT | P | R | F1 | mAP50 | mAP50:95 | ECE raw → cal |
|---|---|---|---|---|---|---|---|---|
| Czech+India | 452 | 795 | 0.589 | 0.464 | 0.519 | 0.490 | 0.196 | 0.126 → 0.029 |
| Japan | 1,271 | 2,382 | 0.635 | 0.513 | 0.567 | 0.565 | 0.269 | 0.141 → 0.022 |
| US | 725 | 1,671 | 0.641 | 0.744 | 0.688 | 0.629 | 0.352 | 0.137 → 0.018 |
| China MotorBike (unseen) | 1,977 | 4,650 | 0.529 | 0.233 | 0.323 | 0.265 | 0.106 | 0.106 → 0.052 |

## 7. Model size, inference latency and application processing time

Measured on an Apple M1 laptop (8 GB). 60 held-out test images (20 per country), 5 warm-up runs. Times are mean / median / 90th percentile in ms.

| Measure | final (YOLO11s expanded640) | deployed (YOLO11n full640) |
|---|---|---|
| File size (MB) | 19.19 | 5.51 |
| Parameters (M) | 9.43 | 2.61 |
| GFLOPs at 640 px | 21.7 | 6.6 |
| Model inference, Apple M1 GPU (MPS) | 35 / 35 / 36 | 16 / 17 / 17 |
| Model inference, CPU only | 107 / 104 / 110 | 62 / 62 / 65 |
| Full analysis, no XAI (detection + severity + recommendation) | 34 / 34 / 36 | 17 / 17 / 17 |
| Full analysis with per-detection HiResCAM | 314 / 306 / 443 | 167 / 160 / 255 |
| Full application request (upload → stored report, POST /api/detect) | 324 / 317 / 456 | 178 / 174 / 259 |
| Mean detections per image | 2.15 | 1.75 |

About 90% of the application time is the HiResCAM step, which needs one backward pass per detection.

## 8. Severity and recommendation checks (pooled CI+Japan+US test, final model)

**Coverage:** 4,489 detections on 2,448 images. Every detection received a severity level and a class-specific maintenance rule; there were 0 fallback recommendations.

**Box-size sensitivity of severity:** for each correct detection, the severity computed from the predicted box is compared with the severity from its matched ground-truth box (same rules).

| Damage type | Correct detections | Same severity | Within one level | Predicted higher | Predicted lower |
|---|---|---|---|---|---|
| Longitudinal crack | 1,189 | 89.7% | 100.0% | 6.5% | 3.9% |
| Transverse crack | 624 | 87.8% | 100.0% | 7.7% | 4.5% |
| Alligator crack | 724 | 84.3% | 100.0% | 9.4% | 6.4% |
| Pothole | 297 | 90.9% | 100.0% | 5.7% | 3.4% |
| **Overall** | 2,834 | 88.0% | 100.0% | | |

**Manual-verification flag** (calibrated confidence < 0.50):
- Flagged: 1,278 detections (28.5%), observed precision 0.405.
- Not flagged: 3,211 detections, observed precision 0.722.
- So the flag picks out the detections that are actually less reliable.

## 9. Explanation faithfulness (HiResCAM deletion test, final model)

**Setup:** 40 Czech+India test images with 65 detections. Each row greys out the share of image pixels that the heatmap ranks highest, then re-runs the model.

The values are the mean relative drop of the detection's score.

| Pixels removed | HiResCAM | Random (matched in-box share) | EigenCAM | Random (global) | HiResCAM − matched [95% CI], Wilcoxon p |
|---|---|---|---|---|---|
| 1% | 96.2% | 80.0% | 4.7% | 5.2% | +16.3 pp [10.8, 22.0], p = 1.4e-11 |
| 3% | 100.0% | 93.5% | 6.3% | 10.1% | +6.4 pp [2.1, 13.2], p = 3.4e-10 |
| 5% | 100.0% | 97.9% | 7.6% | 14.0% | +2.0 pp [0.7, 3.6], p = 2.5e-08 |
| 10% | 100.0% | 98.6% | 17.6% | 22.2% | +1.4 pp [0.4, 2.5], p = 8.2e-09 |
| 20% | 100.0% | 99.0% | 35.4% | 46.8% | +1.0 pp [0.2, 1.8], p = 1.6e-10 |

- Heatmap mass inside the detection's own box: 87.3%.
- Caveats: greying pixels is itself an out-of-distribution perturbation, and the test measures faithfulness to the model, not whether the model is right.
