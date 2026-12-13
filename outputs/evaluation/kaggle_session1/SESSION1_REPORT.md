# Kaggle Session 1: results (10 Dec 2026)

## Run details
- **Notebook:** `rdd-auto` version 2, on 2× Tesla T4.
- **Software:** torch 2.11.0+cu130, Ultralytics 8.4.231.
- **Seeds:** seed 0 only; every result below comes from a single run.
- **GPU quota:** 3.17 h for this session (4.13 h used of 30 this week).

**Evidence files:**
- Raw outputs and weights: `outputs/kaggle/rdd-auto/latest-20261210-155344/`
- Analysis: `session_analysis.json`. It contains the local re-evaluation, confidence distributions and
  paired 25-frame-group bootstrap CIs (B = 2000).

**Run summary:**

| Run | Epochs | Best epoch | GPU-h |
|---|---|---|---|
| A0 | 25/25 | 25 | 0.19 |
| A1 | 60/60 | 49 | 0.45 |
| A4 | 60/60 | 60 | 1.36 |
| A5 | 60/60 | 53 | 1.04 |
| B1 | 67/80 (early stop, patience 20) | 47 | 3.02 |

**Training health:** losses decreased monotonically for every run, with no failures, pauses or
resumes. Data preparation took 17 s, and all 25,960 pool files were SHA-256 verified.

**Parity checks:**
- Local MPS re-evaluation agrees with the Kaggle CUDA evaluation within 0.006 mAP50 for every run.
- The CUDA-vs-MPS parity of the shipped models is within 0.003.

## Headline metrics (Kaggle CUDA evaluation)

**Conventions:**
- mAP uses conf 0.001 and NMS IoU 0.6.
- P/R/F1 use conf 0.25, NMS IoU 0.5 and greedy IoU ≥ 0.5 matching.

**Czech + India test** (452 images, fixed since the start of the project):

| Model | mAP50 | mAP50-95 | P | R | F1 | AP50 long. | AP50 transv. | AP50 allig. | AP50 pothole | Transverse R@.25 |
|---|---|---|---|---|---|---|---|---|---|---|
| A0 baseline recipe (cloud) | 0.364 | 0.141 | 0.596 | 0.265 | 0.367 | 0.377 | 0.230 | 0.491 | 0.358 | 0.10 |
| A1 baseline recipe, 60 ep | 0.376 | 0.151 | 0.573 | 0.298 | 0.392 | 0.399 | 0.223 | 0.538 | 0.344 | 0.16 |
| A4 full640 + RFS (cloud) | 0.424 | 0.167 | 0.519 | 0.390 | 0.445 | 0.411 | 0.263 | 0.581 | 0.444 | 0.32 |
| A5 full640, no RFS | 0.411 | 0.162 | 0.603 | 0.335 | 0.430 | 0.404 | 0.234 | 0.580 | 0.426 | 0.16 |
| **B1 + Japan, 640, RFS** | **0.480** | **0.189** | 0.612 | 0.396 | **0.481** | **0.483** | **0.375** | 0.596 | 0.464 | 0.30 |
| Deployed (M1, reference) | 0.417 | 0.160 | 0.562 | 0.390 | 0.460 | 0.450 | 0.279 | 0.522 | 0.415 | 0.34 |
| Baseline (M1, reference) | 0.343 | 0.133 | 0.559 | 0.268 | 0.362 | 0.389 | 0.177 | 0.493 | 0.312 | 0.03 |

**Japan test** (1,271 images, 577 transverse boxes):

| Model | mAP50 | mAP50-95 | P | R | F1 | AP50 long. | AP50 transv. | AP50 allig. | AP50 pothole | Transverse R@.25 |
|---|---|---|---|---|---|---|---|---|---|---|
| A0 | 0.135 | 0.048 | 0.361 | 0.099 | 0.155 | 0.181 | 0.079 | 0.194 | 0.087 | 0.04 |
| A1 | 0.141 | 0.048 | 0.311 | 0.121 | 0.174 | 0.176 | 0.076 | 0.233 | 0.081 | 0.04 |
| A4 | 0.110 | 0.038 | 0.208 | 0.158 | 0.180 | 0.146 | 0.069 | 0.155 | 0.069 | 0.18 |
| A5 | 0.153 | 0.054 | 0.299 | 0.145 | 0.195 | 0.182 | 0.069 | 0.254 | 0.110 | 0.04 |
| **B1** *(Japan seen in training)* | **0.541** | **0.248** | 0.644 | 0.460 | **0.537** | 0.497 | **0.464** | 0.687 | 0.515 | **0.37** |
| Deployed (M1) | 0.124 | 0.040 | 0.221 | 0.136 | 0.169 | 0.158 | 0.087 | 0.194 | 0.056 | 0.11 |

## Paired 25-frame-group bootstrap (Δ = second − first, 95% CI)

| Comparison | Test set | ΔmAP50 | ΔmAP50-95 | ΔF1@.25 | Δ transverse AP50 |
|---|---|---|---|---|---|
| A4 − A0 (full640 package) | CI | **+0.056 [+0.024, +0.091]** | +0.024 [+0.008, +0.043] | +0.077 [+0.046, +0.109] | +0.025 [−0.059, +0.123] |
| A1 − A0 (25 → 60 epochs) | CI | +0.014 [−0.010, +0.039] | +0.009 [−0.001, +0.021] | +0.033 [+0.004, +0.061] | +0.001 [−0.040, +0.043] |
| A4 − A5 (RFS) | CI | +0.009 [−0.020, +0.041] | +0.004 [−0.008, +0.016] | +0.016 [−0.012, +0.045] | +0.023 [−0.076, +0.141] |
| B1 − A4 (+Japan) | CI | **+0.059 [+0.024, +0.089]** | +0.023 [+0.008, +0.038] | +0.038 [+0.011, +0.067] | **+0.116 [+0.026, +0.189]** |
| B1 − deployed | CI | **+0.061 [+0.028, +0.091]** | +0.029 [+0.014, +0.043] | +0.019 [−0.005, +0.045] | +0.092 [−0.002, +0.176] |
| A4 − A0 | Japan | −0.024 [−0.037, −0.013] | −0.009 [−0.015, −0.004] | +0.025 [+0.007, +0.044] | −0.012 [−0.035, +0.009] |
| A1 − A0 | Japan | +0.006 [−0.006, +0.016] | +0.001 [−0.004, +0.004] | +0.020 [+0.004, +0.038] | −0.002 [−0.021, +0.017] |
| A4 − A5 (RFS) | Japan | **−0.042 [−0.054, −0.030]** | −0.016 [−0.022, −0.011] | −0.018 [−0.033, −0.001] | +0.001 [−0.015, +0.017] |
| B1 − A4 | Japan | +0.429 [+0.406, +0.452] | +0.209 [+0.196, +0.223] | +0.360 [+0.342, +0.380] | +0.393 [+0.351, +0.438] |
| B1 − deployed | Japan | +0.417 [+0.392, +0.440] | +0.207 [+0.193, +0.222] | +0.372 [+0.349, +0.395] | +0.374 [+0.330, +0.417] |

The intervals cover test-set sampling only. They do not cover seed-to-seed training variance:
there is one seed per recipe.

## Confidence distributions (detections at conf ≥ 0.25; median score)

| Model | Test | TPs (median) | FPs (median) | Transverse TPs (median) | Transverse FPs (median) |
|---|---|---|---|---|---|
| A4 | CI | 305 (0.50) | 282 (0.37) | 22 (0.44) | 42 (0.37) |
| A5 | CI | 262 (0.46) | 174 (0.35) | 12 (0.33) | 9 (0.34) |
| B1 | CI | 315 (0.44) | 203 (0.35) | 21 (0.36) | 18 (0.30) |
| Deployed | CI | 310 (0.48) | 242 (0.35) | 25 (0.39) | 22 (0.33) |
| A4 | Japan | 378 (0.42) | **1,445** (0.37) | 101 (0.40) | 531 (0.37) |
| A5 | Japan | 348 (0.40) | 798 (0.34) | 24 (0.32) | 69 (0.32) |
| B1 | Japan | 1,105 (0.50) | 604 (0.35) | 212 (0.40) | 161 (0.33) |
| Deployed | Japan | 325 (0.41) | 1,149 (0.35) | 64 (0.36) | 232 (0.33) |

The full histograms (15 bins, 0.25–1.0, per class) are in `session_analysis.json` → `conf`.

## Findings

1. **Reproduction.**
   - The cloud re-runs land close to the M1 originals: A0 0.364 vs 0.343, and A4 0.424 vs 0.417.
   - The full640 package effect reproduces on the cloud (A4 − A0 = +0.056 [+0.024, +0.091]), a
     little smaller than the M1 estimate (+0.074).
   - The ≈ 0.02 run-to-run difference is the scale of noise that the planned extra seeds should
     quantify.
2. **The schedule is not the main cause.** Training the baseline 60 instead of 25 epochs gives
   +0.014 mAP50 with a CI that includes 0. It improves F1 slightly (+0.033 [+0.004, +0.061]).
3. **RFS: the earlier credit is not supported on mAP.**
   - Czech+India: +0.009 [−0.020, +0.041], not significant.
   - What RFS does change is the operating point. Transverse recall at 0.25 doubles (0.16 → 0.32),
     with more false positives.
   - On Japanese roads RFS is significantly *worse*: −0.042 [−0.054, −0.030], with 1,445 vs 798
     false positives.
   - The data (+57%) and resolution (640) parts of the package have not been separated yet (A2/A3
     not run). Their combined effect is A5 − A0 ≈ +0.047, a point estimate only.
4. **Adding Japanese data is the largest gain measured in the project.**
   - Czech+India mAP50 +0.059 [+0.024, +0.089] vs A4, and +0.061 [+0.028, +0.091] vs the deployed
     model.
   - Transverse AP50 +0.116 [+0.026, +0.189] vs A4.
   - Every class improves, so more data from a similar capture setup also helps the original countries.
   - F1 at the fixed 0.25 threshold improves less vs the deployed model: +0.019 [−0.005, +0.045].
     The threshold was chosen for the old model, and the new model is more conservative
     (precision 0.61 vs 0.56, recall 0.40 vs 0.39).
5. **Japanese roads.**
   - Models trained only on Czech+India stay at 0.11–0.15 mAP50 on Japan. The domain gap is large
     and does not shrink with a better in-domain recipe.
   - B1 reaches 0.541. That is **in-domain**: Japan is in its training data. It is not evidence of
     generalisation to an unseen country.
   - B1's gain on Czech+India does show positive transfer from Japanese data.
6. **Confound in B1 vs A4.** B1 differs from A4 by more than its data:
   - batch 16 vs 8;
   - 80 epochs with patience 20, vs 60 with patience 15;
   - validation set `val_ci_japan` vs `val_ci`, which also changes which checkpoint is selected.

   "+Japan" is the most plausible cause, but a batch-16 A4 control is needed to attribute the gain
   cleanly.
7. **Confidence.**
   - True-positive scores are higher than false-positive scores for every model (medians ≈ 0.44–0.50
     vs ≈ 0.35), but the two distributions overlap heavily.
   - B1's transverse false positives fell from 42 (A4) to 18 on Czech+India.
   - Any calibration must be refitted for whichever model is chosen.

## Caveats
- Single seed per recipe.
- The B1 vs A4 confound described in finding 6.
- No test of B1 on a country it has never seen.
- The deployment threshold (0.25) was not re-tuned on validation for the new models.
