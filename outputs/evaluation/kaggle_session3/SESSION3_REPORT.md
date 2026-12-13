# Session 3 report — expanded data (Czech+India+Japan+US): YOLO11n vs YOLO11s

*11 Dec 2026, final version. It supersedes `SESSION3_REPORT_PRELIM.md`.*

**Sources:**
- Local MPS evaluation, using greedy IoU ≥ 0.5 matching.
- The operating point is conf 0.25 and NMS 0.5.
- mAP is computed at conf 0.001.
- Paired 25-frame-group bootstrap: B = 2000 for tests and B = 300 for validation.

**China MotorBike (`test_unseen_cm`)** is an unseen country. It is reported only, and was never used for any training, validation, calibration or selection decision.

## 1. Runs

| Run | Model | Epochs (early stop, patience 20) | GPU time |
|---|---|---|---|
| B2 s0 | YOLO11n 640 | 72 (best ~52) | 4.3 h |
| B2 s1 | YOLO11n 640 | 72 (best ~52) | 3.0 h |
| C1 s0 | YOLO11s 640 | 58 (best ~38) | 4.6 h |

- All runs completed, with no divergence.
- Weights and logs are in `outputs/kaggle/rdd-auto/latest-20261211-101850/`.

## 2. Model selection on the common validation benchmark (val_b2 = CI + Japan + US val, 2,544 images)

| Model | mAP50 | mAP50-95 | P | R | F1 |
|---|---|---|---|---|---|
| Deployed (full640) | 0.195 | 0.072 | 0.35 | 0.24 | 0.28 |
| B1 s0 / s1 / s2 | 0.544 / 0.539 / 0.539 | 0.25 | 0.62–0.66 | 0.45–0.49 | 0.54–0.55 |
| B2 s0 / s1 | 0.593 / 0.592 | 0.291 / 0.293 | 0.64 | 0.55 | 0.59 |
| **C1 s0** | **0.606** | **0.301** | 0.63 | 0.58 | **0.60** |

Paired bootstrap differences (95% CI):
- **C1 − B2 s0:** mAP50 +0.014 [+0.003, +0.024]; F1 +0.011 [+0.004, +0.019]; transverse AP50 +0.017 [+0.001, +0.036].
- **B2 s0 − B1 s1:** mAP50 +0.054 [+0.037, +0.068].

The pre-registered rule (gap ≥ 0.010) therefore selected the C1 branch for Session 4: a second C1 seed plus YOLO11n at 768 px.

## 3. Held-out test sets

B2 is reported as the 2-seed mean ± SD and B1 as the 3-seed mean ± SD. C1 has a single seed, so its seed variability is not yet known; Session 4 adds the second seed.

| Test | Metric | B1 (3 seeds) | B2 (2 seeds) | C1 (1 seed) |
|---|---|---|---|---|
| Czech+India | mAP50 | 0.470 ± 0.009 | 0.491 ± 0.011 | 0.496 |
| | mAP50-95 | 0.185 ± 0.005 | 0.194 ± 0.006 | 0.197 |
| | P / R / F1 @0.25 | 0.60 / 0.41 / 0.49 | 0.64 / 0.41 / 0.50 | 0.63 / 0.43 / 0.51 |
| | Transverse AP50 | 0.357 ± 0.014 | 0.377 ± 0.058 | 0.389 |
| Japan | mAP50 | 0.542 ± 0.003 | 0.549 ± 0.003 | 0.571 |
| | mAP50-95 | 0.249 | 0.260 ± 0.002 | 0.271 |
| | F1 | 0.55 | 0.55 ± 0.01 | 0.57 |
| | Transverse AP50 | 0.466 | 0.464 ± 0.010 | 0.473 |
| US | mAP50 | 0.447 ± 0.010 | 0.596 ± 0.013 | 0.637 |
| | mAP50-95 | – | 0.339 ± 0.013 | 0.379 |
| | P / R / F1 | – | 0.64 / 0.71 / 0.68 | 0.64 / 0.74 / 0.69 |
| | Transverse AP50 | 0.504 | 0.644 ± 0.008 | 0.652 |
| China MotorBike (unseen) | mAP50 | 0.215 ± 0.015 | 0.251 ± 0.017 | 0.291 |
| | Recall @0.25 | – | 0.19 | 0.22 |
| | Transverse AP50 | – | 0.277 ± 0.044 | 0.353 |

### Paired bootstrap differences (95% CI, B = 2000)

| Test | C1 − B2 s0, mAP50 | B2 s0 − B1 s1, mAP50 | C1 − deployed, mAP50 |
|---|---|---|---|
| Czech+India | +0.001 [−0.024, +0.029] (n.s.) | +0.024 [−0.000, +0.048] (borderline) | +0.081 [+0.040, +0.120] |
| Japan | +0.025 [+0.011, +0.037] | +0.001 [−0.015, +0.016] (n.s.) | +0.448 |
| US | +0.032 [−0.016, +0.065] (n.s.) | +0.150 [+0.100, +0.191] | +0.475 |
| China MotorBike | +0.027 [+0.014, +0.040] | +0.037 [+0.026, +0.048] | +0.258 |

Bootstrap CIs cover test-image sampling only, not seed variability. The B2 seed SD on Czech+India (0.011 mAP50; 0.058 transverse AP50) is the same size as the C1 − B2 difference there.

## 4. Confidence and calibration (raw scores, no calibration applied)

"Correct" means a detection matched to a ground-truth box at IoU ≥ 0.5. ECE uses 10 bins over scores ≥ 0.25.

| Test | Model | TP mean / median | FP mean / median | % TP ≥0.5/0.6/0.7/0.8 | Prec ≥0.5/0.7 | ECE |
|---|---|---|---|---|---|---|
| ci | B1_japan640_rfs s1 | 0.48 / 0.48 | 0.38 / 0.35 | 44/25/7/2 | 0.79/0.92 | 0.153 |
| ci | B2_us640_rfs s0 | 0.47 / 0.45 | 0.38 / 0.36 | 36/22/10/1 | 0.82/0.94 | 0.203 |
| ci | B2_us640_rfs s1 | 0.48 / 0.46 | 0.39 / 0.36 | 42/23/9/2 | 0.82/0.88 | 0.182 |
| ci | C1_us640_11s_rfs s0 | 0.48 / 0.47 | 0.40 / 0.37 | 43/25/8/0 | 0.76/0.93 | 0.174 |
| ci | local_deployed | 0.49 / 0.48 | 0.38 / 0.35 | 45/26/8/2 | 0.78/0.96 | 0.120 |
| japan | B1_japan640_rfs s1 | 0.52 / 0.51 | 0.39 / 0.36 | 53/35/18/4 | 0.84/0.97 | 0.148 |
| japan | B2_us640_rfs s0 | 0.53 / 0.52 | 0.40 / 0.37 | 52/35/19/6 | 0.83/0.94 | 0.168 |
| japan | B2_us640_rfs s1 | 0.52 / 0.52 | 0.39 / 0.36 | 54/36/20/5 | 0.86/0.96 | 0.169 |
| japan | C1_us640_11s_rfs s0 | 0.53 / 0.54 | 0.40 / 0.37 | 56/38/20/3 | 0.84/0.95 | 0.156 |
| japan | local_deployed | 0.44 / 0.41 | 0.38 / 0.35 | 32/15/3/0 | 0.39/0.37 | 0.172 |
| us | B1_japan640_rfs s1 | 0.48 / 0.47 | 0.39 / 0.36 | 43/23/8/1 | 0.79/0.85 | 0.182 |
| us | B2_us640_rfs s0 | 0.53 / 0.54 | 0.40 / 0.37 | 57/36/15/3 | 0.84/0.92 | 0.163 |
| us | B2_us640_rfs s1 | 0.52 / 0.52 | 0.40 / 0.37 | 54/32/15/3 | 0.83/0.93 | 0.159 |
| us | C1_us640_11s_rfs s0 | 0.54 / 0.53 | 0.41 / 0.38 | 57/37/18/4 | 0.81/0.94 | 0.146 |
| us | local_deployed | 0.46 / 0.45 | 0.39 / 0.36 | 36/18/6/1 | 0.60/0.78 | 0.027 |
| unseen_cm | B1_japan640_rfs s1 | 0.41 / 0.38 | 0.37 / 0.34 | 22/10/2/0 | 0.64/0.94 | 0.099 |
| unseen_cm | B2_us640_rfs s0 | 0.44 / 0.41 | 0.38 / 0.35 | 30/14/5/0 | 0.69/0.91 | 0.124 |
| unseen_cm | B2_us640_rfs s1 | 0.45 / 0.42 | 0.38 / 0.35 | 34/18/6/2 | 0.71/0.85 | 0.101 |
| unseen_cm | C1_us640_11s_rfs s0 | 0.43 / 0.41 | 0.39 / 0.36 | 29/13/2/0 | 0.65/0.72 | 0.107 |
| unseen_cm | local_deployed | 0.41 / 0.39 | 0.40 / 0.37 | 21/8/2/0 | 0.15/0.1 | 0.258 |

Median confidence of correct detections (TP), per class:

| Test | Model | long | trans | allig | pothole (TP median conf) |
|---|---|---|---|---|---|
| ci | B2_us640_rfs_s0 | 0.43 | 0.37 | 0.54 | 0.45 |
| ci | C1_us640_11s_rfs_s0 | 0.46 | 0.40 | 0.54 | 0.47 |
| us | B2_us640_rfs_s0 | 0.56 | 0.48 | 0.60 | 0.54 |
| us | C1_us640_11s_rfs_s0 | 0.58 | 0.47 | 0.55 | 0.57 |

![reliability](reliability.png)

### What this shows

1. **Raw scores are under-confident in-domain.**
   - Precision of detections scoring ≥ 0.5 is 0.76–0.86, but the median TP score is only 0.45–0.54.
   - The reliability curves lie above the diagonal for all CI/Japan/US models; ECE is 0.15–0.20.
   - This is the expected behaviour of YOLO11's task-aligned (IoU-coupled) class score.
   - The low raw scores reflect the score definition, not weak detections. A monotone calibration fitted on validation (temperature or isotonic, global and per-class) should therefore raise the displayed confidence without changing the ranking or the mAP.
2. **Model differences in confidence are small.**
   - C1 and B2 have nearly identical TP/FP distributions.
   - C1 has a slightly lower ECE on Japan and US (0.156 / 0.146 vs 0.168 / 0.163).
3. **Transverse cracks get the lowest confidence**: median TP 0.37–0.48, versus 0.54–0.60 for alligator cracks. They are also the weakest class on Czech+India.
4. **The deployed model's low ECE on US (0.027) is not a good sign.** Its scores and precision are both low (0.60 at ≥ 0.5), so the scores match only because the model is weak there.
   - On Japan and China MotorBike the deployed model is badly over-confident: only 0.15 of its detections scoring ≥ 0.5 on China MotorBike are correct.
   - All expanded-data models stay under-confident or close to calibrated on China MotorBike (ECE 0.10–0.12).
5. **TP and FP scores overlap heavily** (FP median 0.35–0.38 vs TP 0.45–0.54). Any threshold therefore trades recall for precision. On 12 Dec the threshold will be chosen on validation for F1 or a stated precision target, and the recall cost will be reported; it will not be raised to hide weak predictions.

## 5. Against the targets

| Target | Status (C1 / B2, test) |
|---|---|
| mAP50 0.55–0.65 | Met on US (0.60–0.64) and Japan (0.55–0.57). Not met on Czech+India (0.49–0.50). |
| mAP50-95 0.25–0.30 | Met on Japan (0.26–0.27). Exceeded on US (0.34–0.38). Not met on Czech+India (0.19–0.20). |
| Precision ≥ 0.70 | Not met at conf 0.25 (0.63–0.65). Met at conf ≥ 0.5 (0.76–0.86), but with a recall cost. To be set on validation. |
| Recall 0.55–0.65 | Exceeded on US (0.71–0.74). Below on Japan (0.47–0.51) and Czech+India (0.41–0.43). |
| Transverse AP50 ≥ 0.50 | Met on US (0.64–0.65). Not met on Japan (0.46–0.47) or Czech+India (0.34–0.42). |

## 6. Conclusions

1. **The expanded data (adding US) is the largest single gain.**
   - US +0.15 mAP50, significant.
   - China MotorBike (unseen) +0.037, significant.
   - Japan unchanged.
   - Czech+India +0.024, borderline.
   - No regression anywhere.
2. **YOLO11s (C1) is better than YOLO11n (B2) on the validation benchmark**: +0.014 mAP50, CI excludes 0.
   - On tests it is better on Japan and China MotorBike, and not significantly different on Czech+India and US.
   - With one C1 seed, the Session 4 second seed is needed before claiming a robust gain.
   - Cost: YOLO11s has 9.4 M vs 2.6 M parameters and needs 21.4 vs 6.4 GFLOPs. Its inference latency in the app will be measured on 12 Dec.
3. **No technical problems were found.** Session 4 was launched at 10:30 with explicit approval: `C1_us640_11s_rfs:1` plus `B3_us768_rfs:0`, budget 8 h. It is the final training session.
