# Kaggle Session 2: results (10–11 Dec 2026)

## Run details
**Notebook:** `rdd-auto` version 3, on 2× T4, 17:16 → 00:00.

**GPU quota:**
- This session: 6.7 GPU-h.
- Cumulative: 10.83 h used of 30, so 19.17 h left until the reset on 12 Dec 00:00 UTC.

**Runs:** every run completed, with no pauses or errors.

| Run | Epochs | Best epoch | Training time | Notes |
|---|---|---|---|---|
| B1 seed 1 | 73 | 53 | 3.99 h | |
| B1 seed 2 | 68 | 48 | 3.79 h | |
| B1u (no RFS) | 80 | 62 | 2.83 h | |
| A6 (Czech+India-only control) | 70 | 50 | 1.50 h | identical recipe to B1: yolo11n, 640, batch 16, 80 ep, patience 20, RFS, checkpoint selected on `val_ci_japan` |

**Evidence:**
- `session_analysis.json`: local MPS re-evaluation of 11 models on 4 test sets, confidence statistics, ECE, reliability, and the paired 25-frame-group bootstrap (B = 2000).
- `reliability.png`
- `summary_tables.txt`
- Raw outputs and weights: `outputs/kaggle/rdd-auto/latest-20261211-000006/`

Local re-evaluation matches the Kaggle CUDA numbers within ≤ 0.006 mAP50.

## Two kinds of uncertainty, reported separately
- **Seed-to-seed (training) variability.** B1 was trained with 3 seeds (0, 1, 2). Values are
  mean ± SD (n = 3, ddof = 1).
- **Test-set sampling uncertainty.** Paired group bootstrap, 95% CIs. The bootstrap comparisons use
  **B1 seed 0** (the strongest seed on `test_ci`), so they slightly favour B1. The 3-seed mean is
  given alongside.

## B1 reproducibility: 3 seeds, mean ± SD
| Test set | mAP50 | mAP50-95 | P@.25 | R@.25 | F1@.25 | Transverse AP50 |
|---|---|---|---|---|---|---|
| Czech+India | 0.470 ± 0.009 | 0.185 ± 0.005 | 0.603 ± 0.006 | 0.405 ± 0.010 | 0.485 ± 0.008 | 0.357 ± 0.014 |
| Japan (in training) | 0.542 ± 0.003 | 0.249 ± 0.002 | 0.634 ± 0.015 | 0.485 ± 0.023 | 0.549 ± 0.009 | 0.466 ± 0.009 |
| US (**unseen**) | 0.447 ± 0.010 | 0.226 ± 0.008 | 0.635 ± 0.012 | 0.457 ± 0.026 | 0.531 ± 0.014 | 0.504 ± 0.002 |
| China MotorBike (**unseen**) | 0.215 ± 0.015 | 0.080 ± 0.008 | 0.455 ± 0.038 | 0.173 ± 0.017 | 0.251 ± 0.022 | 0.239 ± 0.012 |

- Seed SD is ≈ 0.01 mAP50. That is about a third of the half-width of the bootstrap CIs, so
  test-set sampling dominates the uncertainty.
- B1 seed 0's Session 1 value (0.480) was the best of the three seeds. **0.470 ± 0.009 is the
  figure to report.**

## Single-seed comparison models (local evaluation)
| Model | Test set | mAP50 | mAP50-95 | P | R | F1 | Transverse AP50 |
|---|---|---|---|---|---|---|---|
| Deployed (M1) | CI / JP / US / CM | 0.417 / 0.124 / 0.162 / 0.033 | 0.160 / 0.040 / 0.058 / 0.009 | 0.56 / 0.22 / 0.42 / 0.14 | 0.39 / 0.14 / 0.29 / 0.06 | 0.46 / 0.17 / 0.34 / 0.08 | 0.28 / 0.09 / 0.17 / 0.05 |
| A6 control | CI / JP / US / CM | 0.408 / 0.132 / 0.169 / 0.023 | 0.148 / 0.047 / 0.061 / 0.006 | 0.54 / 0.25 / 0.42 / 0.15 | 0.36 / 0.14 / 0.26 / 0.02 | 0.43 / 0.18 / 0.32 / 0.04 | 0.28 / 0.08 / 0.19 / 0.03 |
| B1u (no RFS) | CI / JP / US / CM | 0.444 / 0.539 / 0.458 / 0.198 | 0.176 / 0.252 / 0.232 / 0.075 | 0.62 / 0.65 / 0.65 / 0.45 | 0.40 / 0.47 / 0.46 / 0.13 | 0.49 / 0.55 / 0.54 / 0.20 | 0.32 / 0.43 / 0.49 / 0.19 |

## Paired bootstrap (Δ, 95% CI)
| Comparison | Test set | ΔmAP50 | ΔmAP50-95 | ΔF1 | Δ transverse AP50 |
|---|---|---|---|---|---|
| **B1 − A6 (Japanese data, matched recipe)** | CI | **+0.069 [+0.041, +0.096]** | +0.041 [+0.027, +0.055] | +0.047 [+0.017, +0.075] | +0.092 [+0.027, +0.158] |
| | US (unseen by both) | **+0.265 [+0.227, +0.353]** | +0.157 [+0.137, +0.201] | +0.196 [+0.164, +0.230] | +0.311 [+0.267, +0.348] |
| | China MotorBike (unseen) | **+0.196 [+0.183, +0.210]** | +0.081 [+0.073, +0.088] | +0.204 [+0.188, +0.221] | +0.198 [+0.176, +0.222] |
| | Japan | +0.409 [+0.385, +0.429] | +0.201 | +0.362 | +0.379 |
| B1 − B1u (RFS with Japanese data) | CI | +0.034 [+0.007, +0.057] | +0.013 [+0.002, +0.025] | −0.005 [−0.029, +0.019] | +0.053 [−0.016, +0.124] |
| | Japan | +0.001 [−0.012, +0.015] | −0.004 | −0.009 | +0.030 [−0.003, +0.063] |
| | US | −0.023 [−0.057, +0.019] | −0.014 | −0.021 [−0.040, −0.003] | +0.013 |
| | China MotorBike | +0.022 [+0.012, +0.032] | +0.011 | +0.040 [+0.029, +0.053] | +0.037 [+0.020, +0.051] |
| B1 − deployed | CI | +0.061 [+0.028, +0.091] | +0.029 [+0.014, +0.043] | +0.019 [−0.005, +0.045] | +0.092 [−0.002, +0.176] |
| | US | +0.273 [+0.237, +0.342] | +0.160 | +0.173 | +0.334 |
| | China MotorBike | +0.186 [+0.174, +0.200] | +0.078 | +0.159 | +0.181 |

Measured against the 3-seed mean instead of seed 0:
- B1 − A6 on CI ≈ +0.062.
- B1 − B1u on CI ≈ +0.026. This is about 3 seed-SDs, but B1u has only one seed.

## Confidence reliability (detections ≥ 0.25)

| Model | Test set | TP mean / median | FP mean / median | % of TPs ≥ .5 / .6 / .7 / .8 | Precision of detections ≥ .5 / .6 / .7 | ECE |
|---|---|---|---|---|---|---|
| B1 seed 1 | CI | 0.48 / 0.48 | 0.38 / 0.35 | 44 / 25 / 7 / 2 | 0.79 / 0.87 / 0.92 | 0.153 |
| B1 seed 1 | Japan | 0.52 / 0.51 | 0.39 / 0.36 | 53 / 35 / 18 / 4 | 0.84 / 0.92 / 0.97 | 0.148 |
| B1 seed 1 | US | 0.48 / 0.47 | 0.39 / 0.36 | 43 / 23 / 8 / 1 | 0.79 / 0.87 / 0.85 | 0.182 |
| B1 seed 1 | China MotorBike | 0.41 / 0.38 | 0.37 / 0.34 | 23 / 10 / 2 / 0 | 0.64 / 0.79 / 0.94 | 0.099 |
| Deployed | CI | 0.49 / 0.48 | 0.38 / 0.35 | 45 / 26 / 8 / 2 | 0.78 / 0.81 / 0.96 | 0.120 |
| Deployed | China MotorBike | 0.41 / 0.39 | 0.40 / 0.37 | 21 / 8 / 2 / 0 | **0.15 / 0.13 / 0.10** | 0.258 |

**Per class** (B1 seed 1, CI / Japan), median TP score and % of TPs ≥ 0.5:

| Class | Median TP score (CI / Japan) | % of TPs ≥ 0.5 (CI / Japan) |
|---|---|---|
| Alligator | 0.54 / 0.60 | 61 / 66 |
| Pothole | 0.48 / 0.54 | 42 / 60 |
| Longitudinal | 0.45 / 0.48 | 36 / 46 |
| Transverse | 0.41 / 0.42 | 30 / 27 (lowest) |

Full per-class histograms and reliability bins are in `session_analysis.json` → `conf`.

**Interpretation.**
- **In the training domains, B1 is under-confident.** A raw score of 0.5–0.6 corresponds to
  80–90% precision. The high ECE (0.15–0.19) is mostly *under*-confidence, not over-confidence.
  YOLO11's task-aligned training couples the class score to box IoU, which is why raw scores sit
  around 0.4–0.5.
- **Calibration fitted on validation can legitimately raise the displayed scores.** This is not
  inflation: the scores would then match measured precision.
- **Czech+India-only models are badly over-confident on unseen China MotorBike.** For the deployed
  model, only 15% of detections ≥ 0.5 are correct. B1 drops much less (≈ 64%).

## Conclusions
1. **Adding Japanese data is the dominant improvement, and it is causal under a matched recipe.**
   - B1 − A6 = +0.069 mAP50 on CI [+0.041, +0.096].
   - +0.27 on unseen US and +0.20 on unseen China MotorBike.
   - Seed SD is 0.01, so the effect is far larger than training noise.
   - A6 (0.408) ≈ A4 (0.419): batch 16, 80 epochs and the `val_ci_japan` checkpoint selection do
     not explain the gain.
2. **Keep RFS in the final recipe.** With the larger dataset, RFS is neutral on Japan and US and
   gives a small gain on CI (+0.03) and China MotorBike (+0.02). B1u has a single seed.
3. **Targets.** B1 meets none of the targets on CI yet: mAP50 0.47 vs 0.55, recall 0.41 vs 0.55,
   transverse 0.36 vs 0.50. It *does* reach transverse AP50 ≈ 0.50 on US and 0.47 on Japan.
   Thin transverse cracks on CI remain the weakest case (73 test boxes).
