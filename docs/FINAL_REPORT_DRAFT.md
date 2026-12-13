> **Superseded (13 Dec 2026).** The final report is `submission/1_SUBMIT/FINAL_REPORT.pdf` (editable: `FINAL_REPORT.docx`), built from `submission/_build/report/FINAL_REPORT.md`. This draft is kept as a record; its numbers match the final report.

# Road damage detection with explainable YOLO: final report

*Final version, 11 Dec 2026. Every number comes from a measured result in `outputs/evaluation/`.*

## Abstract
We built an explainable road-damage detection system and evaluated it rigorously: a YOLO11 detector with per-detection HiResCAM explanations, rule-based apparent-severity estimates and maintenance recommendations, delivered as a FastAPI + React web application.

**Training and selection:**
- Training ran on free Kaggle T4 GPUs, with 14 cloud runs across 4 sessions.
- Recipes were compared with paired 25-frame-group bootstrap CIs and repeated seeds.
- Adding Japanese and then US training images to the original Czech+India data was the largest gain.
- Larger capacity (YOLO11s) beat YOLO11n on a common validation benchmark: +0.014 mAP50 [+0.003, +0.024], reproducible across two seeds.
- The final model, YOLO11s at 640 px, was selected on validation only.

**Results on the pooled Czech+India+Japan+US held-out test** (2,448 images, 4,848 boxes):
- mAP50 0.605, mAP50:95 0.299, precision 0.631, recall 0.584, F1 0.607 [0.588, 0.623].
- Per-class F1: longitudinal 0.63, transverse 0.56, alligator 0.66, pothole 0.51.
- On China MotorBike, a country never used for training, calibration, thresholds or final model selection, mAP50 falls to 0.265 and recall to 0.23. Pothole detections there are mostly false positives. This quantifies the domain-shift risk.

**Confidence calibration:**
- The detector's raw scores are systematically under-confident: the mean raw score of all reported detections is 0.49, while 63% of them are correct.
- A per-class Platt calibration fitted on validation reduces the pooled test ECE from 0.137 to 0.013 without changing which damage is detected.
- Threshold tuning on validation gave no out-of-fold gain, so the default 0.25 is kept.

**Explanations and severity:**
- In a deletion test against matched random controls, the HiResCAM explanations are faithful: removing the top 1% of heatmap pixels lowers the detection score by 96% vs 80%, p ≈ 10⁻¹¹.
- Apparent severity from predicted boxes matches the ground-truth-box severity for 88% of correct detections.

**Speed:** the application analyses an image in ≈ 0.3 s on an Apple M1 laptop, including explanations.

## 1. Introduction
- **Problem:** automatic detection of four road-damage classes in dashcam images: longitudinal
  crack, transverse crack, alligator crack and pothole. Each detection gets an explanation, an
  apparent severity and a maintenance recommendation.
- **Deliverable:** a web application (FastAPI backend, React frontend) around a YOLO11 detector,
  with detection-targeted HiResCAM explanations and rule-based severity.
- **Questions:**
  1. Which training recipe and data improve detection, measured with statistically sound
     comparisons?
  2. How reliable are the confidence scores?
  3. How well does the detector generalise to a country it has never seen?

## 2. Data
- **Source:** RDD2022 (Arya et al.).
  - Countries used for training: Czech Republic, India, Japan and the United States.
  - China MotorBike is **reserved as an unseen-country test set**. It is never used for training,
    validation, threshold or calibration fitting, or final model selection. Its scores were visible
    during the Session 1–2 recipe decisions (§3, "Use of test data"), so it is not perfectly blind.
- **Class mapping and filtering:** D00 → longitudinal, D10 → transverse, D20 → alligator,
  D40 → pothole. Other classes are dropped, and so are boxes smaller than the minimum size.
- **Leakage control.**
  - Images are grouped into blocks of 25 consecutive frames per country, and whole groups are
    assigned to train/val/test (70/15/15, seed 42).
  - Tests (`backend/tests/test_kaggle_pack.py`) assert that no frame group appears in two splits,
    and that China MotorBike never enters a training or validation list.
  - An MD5 check found **no byte-identical image** shared between the final training set (12,793
    unique images) and `val_b2` or any test set.
- **Fixed test sets**, byte-identical across all experiments:

  | Test set | Images | Boxes | Transverse boxes |
  |---|---|---|---|
  | `test_ci` (Czech + India) | 452 | 795 | 73 |
  | `test_japan` | 1,271 | 2,382 | 577 |
  | `test_us` | 725 | 1,671 | 519 |
  | **Pooled in-domain test (CI + Japan + US)** | **2,448** | **4,848** | **1,169** |
  | `test_unseen_cm` (China MotorBike, unseen) | 1,977 | 4,650 | 1,096 |

  Per-class boxes in the pooled test: longitudinal 1,877, transverse 1,169, alligator 1,156,
  pothole 646. The US contributes only 18 potholes, so pothole results are driven by Czech, India
  and Japan.

- **Validation:** model selection, calibration and threshold choice use `val_b2` = CI + Japan + US
  validation (2,544 images, 5,089 boxes).

- **Class imbalance:** transverse cracks were the rarest training class (329 boxes in the original
  Czech+India training set; 3,089 once Japan was added). Repeat-factor sampling (RFS, t = 0.5) was
  evaluated as a remedy (§5.3).

## 3. Method
- **Detector:** YOLO11n and YOLO11s (Ultralytics 8.4.231), fine-tuned from COCO weights. The final
  model is YOLO11s at 640 px.
- **Training:**
  - `optimizer=auto`, which resolves to SGD (lr0 0.01, momentum 0.9) for these run lengths.
  - Cosine LR schedule, default Ultralytics augmentation, mosaic switched off for the last 5 epochs.
  - 640 px unless stated; 80 epochs with patience 20 for the Session 2–4 runs.
  - The best checkpoint is selected on the validation set.
- **Compute:**
  - Local: Apple M1 (MPS) for the first models.
  - Cloud: Kaggle free tier, 2× Tesla T4, two runs in parallel.
  - CUDA/MPS evaluation parity was checked: |ΔmAP50| ≤ 0.003 on the shipped models, ≤ 0.006 on
    every cloud model.
- **Evaluation protocol:**
  - mAP@50 and mAP@50:95 use the Ultralytics validator (conf 0.001, NMS IoU 0.6).
  - The operating point uses conf 0.25, NMS IoU 0.5, and greedy class-aware matching at IoU ≥ 0.5.
    It reports P, R and F1.
- **Statistics:** two kinds of uncertainty are reported separately.
  1. **Test-set sampling uncertainty:** paired bootstrap over 25-frame groups, 95% percentile CIs.
     B = 2000 for the experiment comparisons (§5) and B = 1000 for the final-model F1 CIs (§6).
  2. **Training (seed) variability:** mean ± SD over independent seeds (n = 3 for B1).
- **Use of test data (disclosure).**
  - The recipe decisions of Sessions 1–2 were informed by test-set results: keeping RFS, and adding
    Japanese and then US training data. These used `test_ci`, `test_japan` and `test_us` (then still
    unseen), with China MotorBike scores reported alongside.
  - From Session 3 onward, every decision used `val_b2` only: model, seed and checkpoint selection,
    calibration and thresholds. The selection rule was written down before the Session 3 results.
  - Consequence: the in-domain test sets are not perfectly pristine. The earlier decisions were
    coarse data and sampling choices, not hyperparameter tuning, but the final test numbers should be
    read as slightly optimistic.
- **Confidence reliability:**
  - TP/FP score distributions per class.
  - Share of TPs at ≥ 0.5/0.6/0.7/0.8.
  - ECE with 10 bins over scores ≥ 0.25, plus reliability diagrams.
  - Calibration is fitted on validation only (§6).
- **Explainability:** detection-targeted HiResCAM on the box/class score of each detection, with
  EigenCAM as a baseline. The v1 explanations were invalidated by the audit and re-implemented
  (`outputs/evaluation/XAI_V1_INVALID.md`, `docs/AUDIT_RESPONSE.md`).
- **Severity and recommendations:** thresholds set at the p50/p85 percentiles of ground-truth box
  size, with cluster escalation (`docs/SEVERITY_AND_RECOMMENDATIONS.md`). The percentiles come from
  the original **Czech+India** training annotations and were not re-derived for Japan and US.

## 4. Experiments
| ID | Data | Model / px | Purpose |
|---|---|---|---|
| Baseline (M1) | CI 2,098 imgs | 11n / 512, 25 ep | first model |
| Deployed "full640" (M1) | CI 3,301 imgs + RFS | 11n / 640, 60 ep | improvement package |
| A0 / A1 | CI baseline set | 11n / 512, 25 / 60 ep | cloud reproduction; schedule effect |
| A4 / A5 | CI full set ± RFS | 11n / 640, 60 ep | RFS effect |
| B1 (3 seeds) | CI + Japan + RFS | 11n / 640, 80 ep, b16 | Japanese data |
| A6 | CI + RFS, B1 recipe | 11n / 640, 80 ep, b16 | matched control for B1 |
| B1u | CI + Japan, no RFS | 11n / 640 | RFS with more data |
| B2 (2 seeds) | CI + Japan + US + RFS | 11n / 640, 80 ep, b16 | US data |
| C1 (2 seeds) | CI + Japan + US + RFS | 11s / 640, 80 ep, b16 | capacity |
| B3 | CI + Japan + US + RFS | 11n / 768, 80 ep, b16 | resolution |

## 5. Results
### 5.1 Reproduction of the M1 models on the cloud (Session 1)
- **The full640 package effect reproduces:** A4 − A0 = +0.056 mAP50 [+0.024, +0.091] on `test_ci`,
  vs +0.074 measured on the M1.
- **Cloud re-runs vs M1 originals:** A0 0.364 vs 0.343, and A4 0.424 vs 0.417.

### 5.2 Training schedule
A1 − A0 = +0.014 mAP50 [−0.010, +0.039], not significant. F1 improves by +0.033 [+0.004, +0.061].

### 5.3 Repeat-factor sampling
- **Czech+India:** A4 − A5 = +0.009 [−0.020, +0.041] mAP50, not significant. RFS doubles transverse
  recall at 0.25 (0.16 → 0.32), with more false positives.
- **Japan:** −0.042 [−0.054, −0.030].
- **With Japanese data:** B1 − B1u.
  - CI: +0.034 [+0.007, +0.057].
  - Japan: +0.001 [−0.012, +0.015].
  - US: −0.023 [−0.057, +0.019].
  - China MotorBike: +0.022 [+0.012, +0.032].
  - RFS is kept.

### 5.4 Adding Japanese training data
- **Session 1 (single seed):** B1 − A4 = +0.059 mAP50 [+0.024, +0.089]; transverse AP50 +0.116
  [+0.026, +0.189].
- **Session 2, B1 over 3 seeds on CI:** mAP50 0.470 ± 0.009, mAP50-95 0.185 ± 0.005, F1 0.485 ±
  0.008, transverse AP50 0.357 ± 0.014.
- **Matched control (A6: same recipe, CI data only):** B1 − A6 = +0.069 [+0.041, +0.096] on CI.
  - +0.265 [+0.227, +0.353] on the unseen US test.
  - +0.196 [+0.183, +0.210] on unseen China MotorBike.
  - A6 (0.408) ≈ A4 (0.419), so the recipe differences do not explain the gain.

### 5.5 Expanded data and capacity
Details: `outputs/evaluation/kaggle_session3/SESSION3_REPORT.md` and
`outputs/evaluation/kaggle_session4/SESSION4_REPORT.md`.

**Validation results (`val_b2`):**

| Model | val mAP50 | val mAP50-95 | val F1 @0.25 |
|---|---|---|---|
| B1 (3 seeds, no US data) | 0.539–0.544 | ≈ 0.25 | 0.54–0.55 |
| B2, YOLO11n 640 (2 seeds) | 0.593 / 0.592 | 0.291 / 0.293 | 0.592 |
| B3, YOLO11n 768 | 0.604 | 0.296 | 0.600 |
| C1, YOLO11s 640 (2 seeds) | 0.606 / 0.613 | 0.301 / 0.304 | 0.603 / 0.609 |

**Adding US data (B2 − B1, median seed):**
- US +0.150 [+0.100, +0.191].
- China MotorBike +0.037 [+0.026, +0.048].
- Japan +0.001 (n.s.).
- CI +0.024 [−0.000, +0.048] (borderline).
- No regression anywhere.

**Capacity (C1 − B2 on `val_b2`):** +0.014 [+0.003, +0.024].
- The two C1 seeds agree: +0.006 [−0.004, +0.016].
- In-domain test mAP50 SD across C1 seeds is ≤ 0.006.

**Resolution (B3 768 − B2 640, YOLO11n):** +0.011 [+0.001, +0.019] on validation; +0.013 on Japan
test; neutral on CI and US. It does not overtake YOLO11s (C1 s1 − B3 = +0.009 [−0.001, +0.020] on
val).

**Test mAP50, mean ± SD over seeds:**

| Model | CI | Japan | US | China MotorBike |
|---|---|---|---|---|
| B1 (3 seeds) | 0.470 ± 0.009 | 0.542 ± 0.003 | 0.447 ± 0.010 | 0.215 ± 0.015 |
| B2 (2 seeds) | 0.491 ± 0.011 | 0.549 ± 0.003 | 0.596 ± 0.013 | 0.251 ± 0.017 |
| C1 (2 seeds) | 0.495 ± 0.001 | 0.568 ± 0.005 | 0.633 ± 0.006 | 0.277 ± 0.019 |

### 5.6 Geographic generalisation
- **Models trained on Czech+India only** reach 0.11–0.15 mAP50 on Japan, against 0.36–0.42
  in-domain.
- **Inference only on countries never trained on** (Session 1 models; written by
  `outputs/evaluation/unseen_s1/session_analysis.json`):

  | Model | US test (725 imgs) mAP50 / F1 | China MotorBike (1,977 imgs) mAP50 / F1 |
  |---|---|---|
  | Baseline (M1) | 0.177 / 0.27 | 0.042 / 0.02 |
  | Deployed (M1) | 0.162 / 0.34 | 0.033 / 0.08 |
  | A0–A5 (CI only) | 0.16–0.19 / 0.28–0.35 | 0.02–0.04 / 0.03–0.11 |
  | B1 (+ Japan) | 0.435 / 0.52 | 0.220 / 0.24 |

- **B1 − deployed on China MotorBike:** +0.186 mAP50 [+0.174, +0.200].
- **Interpretation:** adding a second, large and diverse country is what makes the detector
  transfer. Czech+India-only models do not.
- **Once US is in training,** China MotorBike is the only unseen country:
  - B1 (3 seeds): 0.215 ± 0.015.
  - B2: 0.251 ± 0.017.
  - C1: 0.277 ± 0.019.
  - The final model (C1 s1) scores 0.265, against 0.033 for the previously deployed model.
- **Out of domain:** recall collapses (0.23 vs 0.58 in-domain) and pothole precision falls to
  0.14.

### 5.7 Confidence reliability
- **Session 1 observations:**
  - TP median scores are 0.44–0.50; FP medians are ≈ 0.35. The distributions overlap heavily.
  - Expected for YOLO11, whose task-aligned assigner couples the class score to box IoU.
- **All candidates trained with Japanese/US data are under-confident in-domain:**
  - Raw ECE is 0.13–0.20.
  - Precision of detections scoring ≥ 0.5 is 0.76–0.86.
  - Median TP scores are only 0.45–0.57.
- **The previously deployed CI-only model is over-confident out of domain:** on China MotorBike only
  15% of its detections scoring ≥ 0.5 are correct.
- **The final model has the lowest raw ECE of the candidates** (0.13–0.14 in-domain).
- Calibration is in §6.

## 6. Final model
**Selection rule** (pre-registered 11 Dec, 01:20, before the Session 3 results).
- **Rule:** the highest mAP50 on the common validation benchmark `val_b2` (CI + Japan + US val,
  2,544 images). If the gap is < 0.005, ties are broken by mAP50-95, then transverse AP50, then F1.
- **Never used for selection:** China MotorBike or any test set.
- **Reporting:** for models with several seeds, the mean ± SD is reported, never the best seed.

**Selected model:** `C1_us640_11s_rfs_s1` (YOLO11s 640), with the highest `val_b2` mAP50 (0.613).
- Mean over its two seeds: 0.610, against 0.604 for the best YOLO11n (B3 768).
- Bias note: choosing the better of two seeds on the validation set also used for checkpoint
  selection is slightly optimistic. Test results are reported for both seeds.
- After selection we observed that seed 1 is weaker than seed 0 on China MotorBike
  (−0.026 [−0.038, −0.013]). By protocol this did not change the choice.

**Calibration** (fitted on `val_b2` only; method chosen by 5-fold grouped CV on the Brier score):
- Candidates: global Platt, per-class Platt and per-class isotonic. Per-class Platt had the lowest
  CV Brier (0.15148, against 0.15151 for global Platt, 0.15200 isotonic and 0.15987 raw).
  - This is a practical tie with global Platt. Per-class Platt also has slightly lower CV ECE
    (0.020 vs 0.022).
  - Isotonic has the lowest CV ECE (0.009) but a higher Brier score, and Brier was the criterion
    fixed before fitting.
- The map is monotone within each class, so it changes only the displayed confidence.
- **Pooled in-domain test:** ECE 0.137 → 0.013. Per class, calibrated ECE is ≤ 0.064.
- **China MotorBike:** 0.106 → 0.052 overall, but potholes stay over-confident (0.29 → 0.39). The
  calibration does not transfer out of domain for that class.

**Thresholds:**
- Per-class F1-optimal thresholds fitted on `val_b2` were 0.25 / 0.28 / 0.25 / 0.18.
- Out-of-fold F1 in 5-fold grouped CV inside validation:
  - default 0.25: 0.6088;
  - per-class: 0.6080;
  - global: 0.6073.
- Tuning gave no gain, so 0.25 is kept for every class. The default was added as an explicit
  candidate after the CV results were seen; no test data was involved.
- **On test:** F1 0.607 at 0.25 vs 0.606 with the tuned thresholds.
- **Precision-targeted point (≥ 0.70 on validation):** P 0.697, R 0.505, F1 0.586 on test. It is
  reported as a trade-off and not deployed.

**Final pooled in-domain test** (CI + Japan + US, 2,448 images; pooled counts, not averaged over
countries):

| Damage type | P | R | F1 [95% CI] | AP50 | AP50:95 |
|---|---|---|---|---|---|
| Longitudinal | 0.627 | 0.633 | 0.630 [0.603, 0.653] | 0.664 | 0.365 |
| Transverse | 0.598 | 0.533 | 0.564 [0.529, 0.595] | 0.559 | 0.256 |
| Alligator | 0.696 | 0.626 | 0.659 [0.634, 0.686] | 0.702 | 0.354 |
| Pothole | 0.579 | 0.460 | 0.513 [0.472, 0.551] | 0.495 | 0.222 |
| **Overall** | 0.631 | 0.584 | 0.607 [0.588, 0.623] | 0.605 | 0.299 |

Full tables (TP/FP/FN, raw and calibrated confidence per class, China MotorBike):
`outputs/evaluation/final_model/FINAL_RESULTS_TABLES.md`.

**Severity and recommendation checks** (pooled test, 4,489 detections):
- Every detection receives a class rule; there are 0 fallbacks.
- Severity from the predicted box equals severity from the matched ground-truth box for 88.0% of
  correct detections, and is always within one level.
- The `needs_verification` flag (calibrated confidence < 0.50) marks 28.5% of detections. Their
  observed precision is 0.41, against 0.72 for unflagged detections.

**Cost** (Apple M1, mean ms per image):

| Step | Final YOLO11s | Previous YOLO11n |
|---|---|---|
| Inference (MPS) | 34.6 | 16.5 |
| Inference (CPU) | 107.0 | 61.8 |
| Full app request with HiResCAM | 324.4 | 177.7 |

File size: 19.2 MB (9.4 M parameters) for YOLO11s, against 5.5 MB for YOLO11n.

**App integration:**
- `models/yolo11s_rdd_expanded640.pt` is configured in `ml/configs/config.yaml`.
- The per-class calibration sidecar is applied only when its SHA-256 matches the weights.
- 78 backend/ML tests pass. They include calibration, the fingerprint-checked performance endpoint,
  migration of older databases and serving the web interface. The frontend production build
  succeeds.

**Explanation faithfulness (HiResCAM v2 deletion test, re-run on the final model):**
- **Setup:** 40 Czech+India test images with 65 detections (Japan and US images were not part of
  this test). For each detection, the 1–20% of image
  pixels its heatmap ranks highest are greyed out and the model is re-run. Each condition is
  compared with a *matched* random control that removes the same number of pixels inside the box.
- **Results** (mean relative drop of the detection's region score, image-bootstrap CI, Wilcoxon
  signed-rank test):

  | Pixels removed | HiResCAM | Random (matched) | EigenCAM | Random (global) | HiResCAM − matched [95% CI] |
  |---|---|---|---|---|---|
  | 1% | 96.2% | 80.0% | 4.7% | 5.2% | +16.3 pp [+10.8, +22.0], p = 1.4e−11 |
  | 3% | 99.96% | 93.5% | 6.3% | 10.1% | +6.4 pp [+2.1, +13.2], p = 3.4e−10 |
  | 5% | 99.97% | 97.9% | 7.6% | 14.0% | +2.0 pp [+0.7, +3.6], p = 2.5e−8 |

- **Reading:**
  - Removing the top 1% of HiResCAM pixels makes 98.5% of detections disappear from the app's
    output.
  - 87% of the heatmap mass lies inside the detection's own box.
  - These figures replicate the previous model's (1%: 94.9% vs 77.9% matched), so the explanations
    stay faithful after the model change.
  - The class-agnostic EigenCAM is not faithful to individual detections.
- **Caveats:**
  - Greying pixels is itself an out-of-distribution perturbation.
  - The test measures faithfulness to the model, not whether the model is right.
- **Artefacts:** `outputs/evaluation/yolo11s_rdd_expanded640/xai_v2/`.

## 7. Limitations
- **Test-set reuse:** Session 1–2 recipe decisions used test results (§3), so the in-domain test
  numbers are slightly optimistic. China MotorBike was never used for fitting or selection, but its
  scores were visible during those decisions.
- **Severity scale:** the size percentiles come from Czech+India annotations only. "High" therefore
  means large relative to that subset, not to all four countries.
- **Explanation test coverage:** the deletion test used 40 Czech+India images only.
- **Seeds:** few repetitions (n = 1 for most ablations, n = 3 for B1, n = 2 for B2 and C1).
  Bootstrap CIs do not cover training variance.
- **Seed choice:** the deployed seed was the better of two on validation, which is slightly
  optimistic. On the unseen country it is the weaker seed (−0.026 mAP50).
- **Calibration out of domain:** it was fitted in-domain. On China MotorBike it improves the overall
  ECE but leaves potholes over-confident, so displayed confidences are reliable only for roads
  similar to the training countries.
- **Precision target:** precision ≥ 0.70 is reached only at higher thresholds that cost recall
  (P 0.70 / R 0.51). The deployed default threshold (0.25) gives P 0.63 / R 0.58.
- **Small potholes in US data:** the US test set has only 18 potholes, so pothole results mainly
  reflect Czech, India and Japan.
- **RDD2022 labels:** noisy and inconsistent across countries (e.g. crack extent and the box
  granularity of alligator cracks).
- **Severity:** "apparent severity" comes from image-plane box size and clustering, without camera
  calibration or depth. It is not a physical measurement.
- **Explanations:** saliency maps show which features drive the detection score. They are not
  proof of a causal reason.
- **Compute:** only free GPU (Kaggle T4) was used. YOLO26n, P2-head/SAHI small-object methods and
  models larger than YOLO11s were not explored within the deadline.

## 8. Future work
- YOLO26n with an adapted explainer.
- P2 head or tiled inference for thin cracks.
- Ensembles and test-time augmentation.
- More countries.
- Real-world severity calibration with measured damage.

## References
- Arya, D. et al. *RDD2022: A multi-national image dataset for automatic road damage detection.*
  arXiv:2209.08538, 2022.
- Jocher, G., Qiu, J. *Ultralytics YOLO11*, 2024. https://github.com/ultralytics/ultralytics
- Draelos, R., Carin, L. *Use HiResCAM instead of Grad-CAM for faithful explanations of
  convolutional neural networks.* arXiv:2011.08891, 2020.
- Selvaraju, R. et al. *Grad-CAM.* ICCV 2017.
- Gupta, A., Dollár, P., Girshick, R. *LVIS* (repeat-factor sampling). CVPR 2019.
- Guo, C. et al. *On calibration of modern neural networks.* ICML 2017.
- Küppers, F. et al. *Multivariate confidence calibration for object detection.* CVPR-W 2020.
- Feng, C. et al. *TOOD: Task-aligned one-stage object detection.* ICCV 2021.
- Efron, B., Tibshirani, R. *An Introduction to the Bootstrap*, 1993.
- Platt, J. *Probabilistic outputs for support vector machines and comparisons to regularized
  likelihood methods.* Advances in Large Margin Classifiers, 1999.
- Zadrozny, B., Elkan, C. *Transforming classifier scores into accurate multiclass probability
  estimates.* KDD 2002.
- Muhammad, M. B., Yeasin, M. *Eigen-CAM: Class activation map using principal components.* IJCNN
  2020.
- Petsiuk, V., Das, A., Saenko, K. *RISE: Randomized input sampling for explanation of black-box
  models* (deletion metric). BMVC 2018.
- Brier, G. W. *Verification of forecasts expressed in terms of probability.* Monthly Weather
  Review, 1950.
