# Response to the independent audit (10 Dec 2026)

An external review (Codex) audited the whole project and raised 3 critical (C1–C3) and 12 major and
minor (M1–M12) findings. Each finding was checked against the code, configs, datasets and saved
results. Where a check could be made without retraining, it was run. **No model was retrained, no
weights were changed, and no earlier result file was overwritten.** New results are in
`outputs/evaluation/audit/` and `outputs/evaluation/<model>/xai_v2/`. The scripts that produced them
are in `ml/experiments/audit/` and `ml/evaluate_explainability.py` (v2).

**The most important outcome:** the verification found a real bug in the original XAI deletion test,
which the audit did not identify. For most detections (19 of the 21 checked) it greyed out the **whole image**, so
the earlier "Grad-CAM removes the detection in 100% of cases" result was an artifact. The corrected
test (section 2.1) gives a more modest, and more honest, picture.

---

## 1. Verification of each finding

Verdict key: **Agree** / **Partly agree** / **Disagree**. Type: bug, methodology, documentation,
optional.

| # | Verdict | Type | Evidence and comment | Action |
|---|---|---|---|---|
| C1 XAI deletion only measures disappearance | **Agree, and the cause is worse than stated** | **Implementation bug** + methodology | `delete_topk` used `thr = np.quantile(hm, 1-k)` and deleted `hm >= thr`. HiResCAM maps are ~95% exact zeros (ReLU), so `thr == 0` and **every pixel** was greyed out (measured: 1.000 of the image deleted for 19 of 21 detections checked; the intended 0.100 only when the map had < 90% zeros). The audit's explanation ("heatmap mass is concentrated in the box") is not the cause. Its point that the score was clipped at a 0.01 cut-off is correct. | v1 script archived as `ml/experiments/legacy/evaluate_explainability_v1.py` with a bug note. New v2 test: exact-k% deletion, 5 fractions, 4 heatmaps, raw scores, localisation, paired statistics (§2.1). |
| C2 bootstrap Δ ≠ direct Δ | **Agree**; the cause is partly mis-stated | Statistics / documentation | The old bootstrap's own full-test point values were 0.3408 / 0.4344, not 0.343 / 0.417. Decomposition (`audit/old_bootstrap_discrepancy.json`): val batch size and letterboxing have no effect (batch 1 = batch 8). NMS IoU is **not** the cause either (the old pipeline at NMS 0.6 gives Δ 0.097). The cause is the **matching rule**: greedy confidence-ordered (old) vs Ultralytics IoU-ordered matching, which favoured the final model. | New bootstrap built on the headline validator's own per-image match arrays. It reproduces metrics.json **exactly** before resampling: ΔmAP@50 **+0.074 [+0.043, +0.110]** (§2.2). |
| C3 one run per recipe, no country hold-out | **Agree** (it was already listed as a limitation) | Methodology | `models/FINAL_MODEL.md`, README limitations. One small correction: the test split is not a random image split but a 25-frame-group split, which the audit acknowledges in M3. | Cannot be fixed without training (proposals E3–E5). Per-country *within-country* test metrics added (§2.3). |
| M1 four changes bundled, no ablation | **Agree** (already stated in all docs) | Methodology | `ml/experiments/full640/README.md`. Patience also changed (10 → 15), which the audit correctly notes. | Proposed ablation E1–E3. |
| M2 baseline under-trained | **Agree** | Methodology | `outputs/runs/yolo11n_rdd/results.csv`: best mAP@50 at epoch 24, best mAP@50:95 (Ultralytics fitness) at epoch 25 = last. | Proposed E1 (baseline at 60 epochs). |
| M3 test is not an independent collection | **Agree** | Documentation | The test split is carved from RDD2022 *train* annotations (public test labels are not released). | Wording changed to "within-dataset (Czech + India) held-out test". |
| M4 not deterministic, deps unpinned | **Partly agree** | Reproducibility | `ml/train.py:70` has `deterministic=False`, and `backend/requirements.txt` uses ranges (true). However, `frontend/package-lock.json` pins exact versions (the audit missed it). | `requirements-lock.txt` (exact pip freeze) + `outputs/evaluation/audit/environment.json`. Evaluation reproducibility verified (exact re-aggregation). Checkpoint selection verified (§2.6). Training determinism not changed (it would need retraining to verify). |
| M5 threshold not calibrated | **Agree** | Methodology | 0.25 is the Ultralytics default and was never tuned. One small contradiction: the audit says confidence is "treated as probability-like severity confidence", but confidence does **not** affect severity; it only sets the "verify manually" flag (the audit itself says so later). | Threshold chosen on **val**, calibration fitted on val, evaluated on test (§2.4). Deployed threshold **not changed**; the decision is the user's. |
| M6 severity thresholds from baseline data | **Partly agree** | Documentation | Provenance confirmed: p50/p85 of the baseline training boxes (`audit/severity_provenance.json`). On the deployed model's training set the shift is small for potholes and alligator cracks, but larger for linear cracks: p85 0.36 → 0.39, High share 15% → 19%. | Kept frozen on purpose for comparability with the baseline; this is now stated explicitly. |
| M7 no auth or rate limiting | **Agree** (already a stated limitation, README) | Optional (prototype scope) | `backend/app/api/routes.py`: DELETE is open. An upload size limit exists (15 MB). | Not implemented. Listed as required before any deployment beyond localhost. |
| M8 anchor association with overlaps | **Partly agree** | Minor bug | On all 452 test images (`audit/anchor_association.json`): the old independent argmax gave **1 collision in 552 detections** (final; 0 of 381 for the baseline). Matched IoU median 0.999; 99.6% of matches have IoU ≥ 0.95. | Association is now one-to-one (`YOLOExplainer.match_anchors`), with a unit test and a real-image test. |
| M9 "never worse than random" | **Disagree on the fact, agree it was misleading** | Documentation | In the v1 CSV, Grad-CAM was worse than random for **0 of 66** detections (61 better, 5 ties). The audit's "7.6% where random did better" misreads the 7.6% *random removal rate*. But the claim was meaningless, because of the C1 bug. | Claim removed. v2 reports wins/ties/losses per control and per fraction. |
| M10 mixed NMS/matching conventions | **Agree** | Documentation | mAP comes from Ultralytics val (NMS 0.6, IoU-ordered matching at 10 IoUs); the operating point uses the deployed pipeline (NMS 0.5, greedy IoU-0.5). Both are standard, but they were not stated together. | Kept, so the headline numbers stay comparable; now stated in README and here. The new bootstrap uses each metric's own convention. |
| M11 severity = apparent size | **Agree** (largely documented already) | Documentation | `severity.py`: pixel-box metrics, no depth or perspective. | UI label now reads "Severity basis (apparent size)", with a tooltip; the API and recommendation disclaimers say severity reflects apparent size, not a measured extent. |
| M12 missing tests | **Partly agree** | Test coverage | Correct for XAI, leakage and overlaps. Some items (decompression bombs, auth) are outside the prototype's scope. | +13 tests (`backend/tests/test_xai_and_data_integrity.py`). **57 pass.** |

**Audit statements that were incorrect or contradictory:**
- **C1 cause:** says 100% removal comes from mass in the box. The actual cause is a thresholding bug.
- **C2 cause:** attributes the gap to NMS IoU 0.6 vs 0.5. The actual cause is the matching rule.
- **M9:** claims random beat Grad-CAM for 7.6% of detections. That is false (0 losses); 7.6% is a removal rate.
- **M4:** says the frontend is unpinned. `package-lock.json` pins it.
- **M5:** says confidence is used as "severity confidence". It is not.
- **"Gain comes entirely from finding more damage" listed as unsupported:** it is supported. ΔP = +0.003 [−0.041, +0.045] and ΔR = +0.122 [+0.093, +0.152] (group bootstrap). *Which training change* caused it is what is unsupported.

**Audit statements confirmed:**
- val/test are byte-identical between the datasets;
- there is no frame-group leakage (now an automated test);
- TP/FP/FN matching is correct;
- the CAM maths is correct, with one naming nuance (§2.1);
- the baseline is under-trained;
- the improvement is a package effect.

---

## 2. Corrections and new results (no retraining)

### 2.1 Explainability: corrected deletion test (v2)

**Name of the method.** The implementation computes `ReLU(Σ_c ∂s/∂A_c ⊙ A_c)`: an element-wise
gradient × activation summed over channels, on the three neck outputs (P3/P4/P5), averaged across
scales, for the pre-sigmoid class logit of the anchor that produced the detection. That is
**HiResCAM** (Draelos & Carin, 2020), not standard Grad-CAM, which first averages the gradient into
one weight per channel. In the app and the slides it is still called "Grad-CAM", the family name,
but the docs now state "detection-targeted, multi-scale HiResCAM".

**Protocol.** Same 40 test images as before. Final model: 66 detections; baseline: 49.
- **Deletion:** exactly 1 / 3 / 5 / 10 / 20% of pixels are greyed out, with random tie-breaking.
- **Four heatmaps:**
  - Grad-CAM;
  - EigenCAM;
  - global smooth random (3 draws);
  - **box-matched random** (3 draws): it deletes the same number of pixels inside and outside the
    box as Grad-CAM does.
- **Measured after deletion:**
  - the raw class score of the same anchor and of the best anchor overlapping the box (no NMS, no
    cut-off);
  - whether the detection is still reported at 0.25;
  - the IoU of the best remaining box.
- **Statistics:** 95% CIs from a bootstrap over images; paired Wilcoxon tests.

**Final model.** Relative drop of the raw region score (95% CI), and the share of detections no
longer reported at conf 0.25:

| Deleted | Grad-CAM | Box-matched random | EigenCAM | Global random | Not reported: Grad-CAM / matched / global |
|---|---|---|---|---|---|
| 1% | **0.95** [0.88, 0.99] | 0.78 [0.69, 0.85] | 0.13 [0.04, 0.22] | 0.04 [0.01, 0.07] | 97% / 87% / 11% |
| 3% | **1.00** | 0.94 [0.90, 0.97] | 0.18 | 0.11 | 100% / 98% / 21% |
| 5% | 1.00 | 0.97 | 0.22 | 0.16 | 100% / 100% / 27% |
| 10% | 1.00 | 0.98 | 0.38 | 0.27 | 100% / 100% / 39% |
| 20% | 1.00 | 0.98 | 0.67 | 0.43 | 100% / 100% / 59% |

Paired Grad-CAM − control difference (region-score drop):

| Control | 1% | 3% | 10% | Detections where Grad-CAM was lower |
|---|---|---|---|---|
| Global random | +0.91 [0.84, 0.96] | +0.89 | +0.73 | 0–1 of 66 at every fraction |
| EigenCAM | +0.82 | +0.82 | +0.62 | ≤ 5 of 66 |
| **Box-matched random** | **+0.17 [+0.10, +0.25]**, p < 1e-10 | +0.06 [+0.03, +0.10] | +0.017 [+0.007, +0.030] | 2–6 of 66 |

The baseline model gives the same pattern: vs box-matched random, +0.17 [0.11, 0.24] at 1%; vs
global random, +0.91. Full numbers: `outputs/evaluation/*/xai_v2/summary.json`. Figure:
`presentation/figures/xai_deletion_test.png`.

**What this shows (honest reading):**
1. The heatmaps are faithful in the sense of **location**. Deleting 1% of the image where Grad-CAM
   points removes the detection 97% of the time; deleting 1% at random does so 11% of the time.
   EigenCAM is little better than random.
2. **Most of that effect is explained by "the map is inside the box".** A random map that deletes
   the same number of pixels inside and outside the box is almost as destructive from 3% upwards.
   Grad-CAM's advantage over it is significant but small, and only clear at 1–3%. So the evidence
   that Grad-CAM finds the *specific* pixels inside the box is weak.
3. The test saturates quickly: these YOLO11n detections are fragile to grey patches inside their
   box, and grey patches are themselves out-of-distribution. Finer within-box attribution would
   need smaller deletion fractions, insertion tests or a blur baseline (future work).
4. **Localisation:** after deleting 1% by Grad-CAM, the best remaining same-class box overlaps the
   original with IoU 0.35 on average (0.91 for EigenCAM). The detection is removed rather than
   shifted.

The old v1 results (`xai_faithfulness.json`, `xai_deletion_test.csv`) are kept unchanged. Their
README note (`outputs/evaluation/XAI_V1_INVALID.md`) explains why they must not be cited.

### 2.2 Statistics: exact-convention bootstrap
`ml/experiments/audit/bootstrap_exact.py` hooks into the same `model.val()` call as `evaluate.py`.
It captures the per-image match arrays and **reproduces metrics.json exactly** before resampling:
- mAP@50: 0.343 / 0.4167;
- mAP@50:95: 0.133 / 0.1598;
- TP/FP/FN: 213/168/582 and 310/242/485.

It then resamples 2,000 times, either by image (452) or by **25-frame group** (84 groups; correlated
frames stay together).

| Final − baseline | Point | 95% CI, image bootstrap | 95% CI, frame-group bootstrap |
|---|---|---|---|
| mAP@50 | **+0.074** | [+0.041, +0.109] | **[+0.043, +0.110]** |
| mAP@50:95 | +0.027 | [+0.012, +0.044] | [+0.011, +0.045] |
| Precision @0.25 | +0.003 | [−0.044, +0.049] | [−0.041, +0.045] |
| Recall @0.25 | +0.122 | [+0.093, +0.151] | [+0.093, +0.152] |
| F1 @0.25 | +0.098 | [+0.066, +0.130] | [+0.068, +0.129] |
| Transverse recall @0.25 | +0.315 | [+0.21, +0.42] | [+0.20, +0.44] |

Per-model 95% CIs (group bootstrap):

| Model | mAP@50 | mAP@50:95 | Recall @0.25 |
|---|---|---|---|
| Baseline | [0.314, 0.385] | [0.120, 0.155] | [0.24, 0.30] |
| Final | [0.379, 0.468] | [0.145, 0.186] | [0.35, 0.43] |

The improvement holds under every evaluation convention tried (+0.068 to +0.097), but its size
depends on the convention. The headline convention gives **+0.074**. These intervals cover
test-set sampling only, **not** training-seed variance.

### 2.3 Per-country test metrics (within-country, not cross-country)

| Country (test images / boxes) | Baseline mAP@50 | Final mAP@50 | Δ, 95% group CI | Recall @0.25: baseline → final |
|---|---|---|---|---|
| Czech (182 / 282) | 0.288 | 0.351 | [+0.017, +0.106] | 0.24 → 0.41 |
| India (270 / 513) | 0.291 | 0.345 | [+0.026, +0.088] | 0.28 → 0.38 |

Per-country mAP is lower than the overall figure because AP is averaged over classes within a
smaller set. For example, India has only 5 transverse-crack boxes, and neither model finds them.
Both countries improve. This is **not** evidence of transfer to a new country (proposal E4).

### 2.4 Operating threshold and calibration (final model; chosen on val, reported on test)

| Threshold (how chosen) | Test P | Test R | Test F1 | Test F2 | TP / FP / FN |
|---|---|---|---|---|---|
| **0.25 (deployed, default)** | 0.562 | 0.390 | 0.460 | 0.415 | 310 / 242 / 485 |
| 0.16 (val F1-optimal) | 0.464 | 0.487 | **0.475** | 0.482 | 387 / 448 / 408 |
| 0.06 (val F2-optimal, recall-weighted) | 0.300 | 0.601 | 0.400 | **0.501** | 478 / 1,115 / 317 |
| Per class: long 0.21, trans 0.30, allig 0.25, pothole 0.16 (val F1-optimal) | 0.518 | 0.442 | **0.477** | 0.455 | 351 / 327 / 444 |

Per-class results on test at 0.25 (P / R): longitudinal 0.57 / 0.39, transverse 0.53 / 0.34,
alligator 0.55 / 0.51, pothole 0.57 / 0.33.

**Calibration.** For scores ≥ 0.25 the model is **under-confident**: the observed precision is above
the score in every bin, e.g. scores of 0.48–0.55 are correct 75% of the time.
- Expected calibration error (ECE) on test: 0.120 (val: 0.136).
- After Platt scaling fitted on val, test ECE is **0.051** (Brier 0.231 → 0.215).
- Isotonic regression gives 0.054.

Figure: `presentation/figures/threshold_calibration.png`.

**Not changed in the app.** Lowering the threshold to 0.16 would raise F1 by only +0.015, at the cost
of 85% more false alarms (448 vs 242). The right choice depends on what a missed defect costs
compared with a false alarm, which is the project owner's decision. If calibrated probabilities are
shown to users, Platt scaling is a 2-parameter, val-fitted change (slope 1.456, intercept 0.761 on
the logit).

### 2.5 Severity thresholds
- **Provenance:** confirmed, `audit/severity_provenance.json`.
- **Distribution on the deployed model's training set** (unique images, p50 / p85):

  | Class | Deployed training set | Configured thresholds |
  |---|---|---|
  | Pothole | 0.014 / 0.062 | 0.013 / 0.063 |
  | Alligator | 0.147 / 0.330 | 0.14 / 0.32 |
  | Linear cracks | 0.245 / **0.389** | 0.24 / **0.36** |

- **Decision:** kept frozen, so that the baseline and final reports use the same severity scale.
- **Wording:** severity is now described everywhere as **apparent extent in the image**, not
  engineering severity. It has no engineering validation.

### 2.6 Reproducibility
- **Exact environment:**
  - `requirements-lock.txt` (pip freeze)
  - `outputs/evaluation/audit/environment.json`: Python 3.12.12, torch 2.15.0, Ultralytics 8.4.231, macOS 15.5 arm64, Node 24.21
- **Checkpoint selection:** deployed weights = `best.pt` = the epoch with the highest val
  mAP@50:95 (Ultralytics 8.4 fitness): epoch 25 for the baseline, epoch 51 for the final model.
  The SHA-256 hashes match.
- **Evaluation:** re-running val reproduces metrics.json exactly.
- **Training:** bit-exact reproduction is **not** guaranteed (`deterministic=False`, MPS).
- **New automated tests:**
  - exact-k% deletion on sparse maps (a regression test for the bug);
  - matched-random masks;
  - one-to-one anchor association, synthetic and on a real overlapping-detection image;
  - analysis and storage with no XAI results;
  - XAI with no detections;
  - val/test byte identity;
  - split disjointness;
  - no frame-group leakage.

---

## 3. Proposed training experiments (not started; each needs approval)

Compute estimates come from the measured runs on this M1: baseline 25 epochs ≈ 57 min; full640
60 epochs ≈ 289 min. Cloud figures assume a single modern GPU (roughly 10–20× faster).

| # | Experiment | Research question | Controlled | Contribution | Expected accuracy effect | Cost (M1) | Priority |
|---|---|---|---|---|---|---|---|
| **E1** | Baseline recipe, **60 epochs** (subset, 512 px, no RFS) | How much of +0.074 is just training longer? | Data, size, sampling, seed | **Methodology**: first step of the ablation; answers M2 | Probably +0.01 to +0.04 over the baseline (the run was still peaking) | ≈ 2.3 h | **1** |
| **E2** | full640 **without repeat-factor sampling** | Does oversampling help, especially transverse cracks? | Everything else as final | **Methodology**: isolates RFS | Overall ±0.01; transverse recall likely lower | ≈ 3.7 h | **1** |
| E3 | Full data + RFS at **512 px**, 60 epochs | Is 640 px training needed? | Everything else as final | Methodology: isolates resolution; also faster inference | Probably −0.01 to −0.03 | ≈ 3 h | 2 |
| E4 | **Leave-one-country-out** (train Czech → test India, and the reverse), final recipe | Does the model transfer to unseen roads and cameras? | Recipe, seed | **Methodology**: true generalisation (C3, M3) | Expect a clear drop; that drop is the finding | 2 × ≈ 2–3 h | 2 |
| E5 | **Seeds**: final recipe × 2 more seeds, baseline × 2 more seeds | Is +0.074 larger than run-to-run variance? | Everything except the seed | **Methodology**: training-variance error bars (C3) | None (measurement only) | ≈ 9.6 h + 2 h | 2 (do it on cloud) |
| E6 | **More RDD2022 countries** (e.g. Japan, rich in transverse cracks) | Does more and more diverse data fix recall? | Recipe, val/test kept fixed | **Performance** (+ a new held-out country) | Largest likely gain, especially transverse cracks | > 15 h on M1 → cloud ≈ 1–2 h | 3 (best performance bet) |
| E7 | **Different architecture** (e.g. RT-DETR-l, or YOLO11s/m on the final recipe) | Is capacity the bottleneck once the data is better? | Data, recipe, evaluation | Performance | Uncertain: YOLO11s gave no gain with the old recipe | 5–10 h on M1 → cloud | 4 |
| — | Cloud GPU | Not an experiment: it makes E5–E7 practical | — | — | — | ≈ 1 GPU-hour per full640 run | enabler |

**Recommended next step: E1 + E2** (≈ 6 h on the laptop, or < 1 h on a cloud GPU). Together with the
existing two runs they turn the "package" result into a partial attribution: schedule vs data and
resolution vs oversampling. That is the most-asked question about this project, and the cheapest
step that strengthens its central scientific claim. E5 should follow before any claim about the size
of the gain. E6 is the best bet for *accuracy*, but it changes the dataset and belongs after the
methodology is settled.

---

## 4. Remaining limitations after the audit
- **One training run per recipe:** seed variance is unmeasured; no ablation; no cross-country test.
- **Grad-CAM evidence is weak below box level.** Its faithfulness is shown mostly at the level of
  "the evidence is inside the box"; within the box, the evidence is weak.
- **Confidence:** scores are uncalibrated (under-confident), and the threshold is the untuned
  default.
- **Severity:** apparent image extent only, with thresholds from the baseline training set and no
  engineering validation.
- **Prototype backend:** no authentication or rate limiting.
- **Moderate accuracy:** mAP@50 0.417, recall 0.39.
