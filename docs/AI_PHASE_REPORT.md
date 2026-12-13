# AI phase report

*Written before the web application was built. Later updates:*
- *section 7: the YOLO11n vs YOLO11s comparison;*
- *section 8 (10 Dec 2026): the improvement experiment and the promoted final model.*

> **Deployed model since 10 Dec 2026: YOLO11n "full640"** (section 8). Test mAP@50 0.417, recall
> 0.390 at conf 0.25. Sections 1–7 describe the **baseline** YOLO11n (mAP@50 0.343). It is kept
> unchanged as the documented comparison point.

Status of sections 1–7 as of 9 Dec 2026. Every number below was produced by the scripts in `ml/` on the held-out
**test split** (452 images, 795 boxes) unless marked "val". Nothing is mocked.

## 1. What works

| Step | Status | Evidence |
|---|---|---|
| 1. Dataset subset | ✅ | RDD2022 Czech + India fetched by range request (784 MB). 3,000-image YOLO subset, grouped 70/15/15 split, `verify_dataset.py`: **0 integrity problems** |
| 2. Fine-tune YOLO | ✅ | YOLO11n, COCO → RDD, 25 epochs, 512 px, Apple M1 MPS, ≈57 min (interrupted once by a shutdown and resumed from `last.pt`) |
| 3. Inference | ✅ | `ml/inference.py` on real test images, ~15 ms/image on the M1 GPU |
| 4. Boxes + confidence | ✅ | class, confidence, `[x1,y1,x2,y2]` in original pixels (JSON per image) |
| 5. Explainability | ✅ | Detection-targeted Grad-CAM (HiResCAM) + EigenCAM baseline |
| 6. Saved explanations | ✅ | `outputs/explanations/<img>_explanation.jpg` and `per_detection/<img>_det<k>.jpg` |
| 7. Severity | ✅ | Calibrated rules (p50/p85 of GT sizes), cluster escalation, verification flag; unit-tested |
| 8. Recommendations | ✅ | YAML rule table; unit-tested for every class × level |
| 9. Evaluation | ✅ | P, R, mAP, per-class, confusion matrix, PR curves, TP/FP/FN galleries, latency, size; YOLO11n vs YOLO11s comparison (section 7) |

## 2. Model metrics: baseline YOLO11n (test split)

| Metric | Value |
|---|---|
| Precision (Ultralytics, best-F1 point) | 0.403 |
| Recall | 0.377 |
| **mAP@50** | **0.343** |
| mAP@50:95 | 0.133 |
| Latency, M1 GPU (MPS), end-to-end predict | 10.7–11.5 ms (≈ 87–93 FPS; two runs) |
| Latency, M1 CPU | 39.5–41.1 ms (≈ 24–25 FPS) |
| Size / parameters | 5.5 MB / 2.61 M |

| Class | Test boxes | P | R | mAP@50 | mAP@50:95 |
|---|---|---|---|---|---|
| longitudinal_crack | 267 | 0.473 | 0.378 | 0.389 | 0.149 |
| transverse_crack | 73 | 0.362 | 0.247 | 0.177 | 0.061 |
| alligator_crack | 174 | 0.400 | 0.540 | **0.493** | 0.200 |
| pothole | 281 | 0.378 | 0.342 | 0.312 | 0.121 |

Note: Ultralytics' `confusion_matrix*.png` is built at the validation confidence of 0.001 (the
mAP setting), so its diagonal (e.g. 0.84 for longitudinal cracks) is *not* the recall at the
deployed threshold. It is useful for seeing which classes are confused with each other. Even at
0.001, 25% of transverse cracks are never matched by any box (the highest miss rate of any class),
and 7% are labelled as longitudinal cracks.

**At the deployment threshold (conf 0.25, IoU 0.5):** 213 TP, 168 FP, 582 FN →
precision 0.56, **recall 0.27**, F1 0.36. Transverse cracks: 2 of 73 found.

**Context.** RDD2022 is a hard benchmark. Published YOLO-family results on full country subsets
reach roughly 0.5–0.7 mAP@50 (F1 ≈ 0.6–0.7 in the CRDDC challenge), with larger models,
higher resolution, far more data and 100+ epochs. Our model is a 2.6 M-parameter nano model
trained for 25 epochs on 2,098 images. Its validation mAP was still rising in the last epoch
(0.304 → 0.314 over epochs 20–25), so it is **under-trained**, not saturated.

## 3. Sample predictions of the baseline (archived in `outputs/baseline_yolo11n/samples/`)

```
India_004320: #1 Longitudinal Crack 0.41 → High → "Consider resurfacing; a structural inspection may be required" (urgent)
              #2 Pothole 0.30 → Low [needs verification] → "Monitor and schedule minor patching" (routine)
India_006444: #1 Alligator Crack 0.25 → Low  [needs verification] → "Seal and monitor" (planned)
              #2 Alligator Crack 0.25 → Medium [needs verification] → "Partial-depth patching and inspection ..." (planned)
Czech_000247: #1 Longitudinal Crack 0.35 → Medium [needs verification] → "Crack sealing plus a pavement condition inspection"
Czech_000246, India_004110, India_004312: no detection (all contain labelled damage → false negatives)
```

Panels (original | detection | explanation): `outputs/baseline_yolo11n/samples/*_panel.jpg`.
Typical miss: `outputs/baseline_yolo11n/samples/example_missed.jpg` (small, distant defects).
The deployed model's outputs on the same images are in section 8.

## 4. Explanation outputs (baseline)

> **Corrected 10 Dec 2026.** The original deletion test here reported Grad-CAM 0.368 vs random 0.105,
> and "beats random for 98%". It had a thresholding bug that greyed out the whole image for most
> detections, so those numbers are **invalid** (`outputs/evaluation/XAI_V1_INVALID.md`). Below are the
> corrected v2 results (`ml/evaluate_explainability.py`; full analysis in `docs/AUDIT_RESPONSE.md` §2.1).

Baseline, 40 test images, 49 detections. Relative drop of the raw detection score after greying out
the k% of pixels each map ranks highest:

| k | Grad-CAM (HiResCAM) | Box-matched random | EigenCAM | Global random |
|---|---|---|---|---|
| 1% | **0.96** | 0.79 | 0.04 | 0.05 |
| 10% | **1.00** | 0.97 | 0.10 | 0.25 |

- **vs EigenCAM and global random:** Grad-CAM is far better, and never worse for any detection.
- **EigenCAM** (class-agnostic) is no better than random: it highlights trees, sky and vehicles.
  That confirms the choice of a detection-targeted method.
- **vs box-matched random:** a random map that deletes the same number of pixels inside and outside
  the box is almost as damaging. Grad-CAM's advantage is +0.17 [0.11, 0.24] at 1%, and small from 3%
  upwards. Most of the measured faithfulness is therefore "the evidence is inside the box".
- **Heatmap mass in the box:** 92%.
- **Association:** each explanation is matched to its raw prediction (median IoU 0.999). Since the
  audit, the matching is one-to-one.

## 5. Technical limitations

1. **Low recall (0.27 at conf 0.25).** The demo will miss many defects, especially small or
   distant ones and transverse cracks. Lowering the threshold to ~0.15 trades precision for recall.
2. **Under-trained:** 25 epochs, 512 px, 3k images, chosen for the 8 GB M1's memory and time.
3. **Severity is relative and perspective-dependent:** a crack near the camera looks long
   (India_004320 rated High). The thresholds are a dataset-relative scale, not engineering limits.
4. **Nested duplicate boxes** (one alligator box inside another) are not removed by class-wise NMS.
5. **Domain:** Czech + Indian dash-cam images only. Other countries and cameras will differ.
6. **XAI resolution:** the finest map is stride 8, so thin cracks appear as blobs.

## 6. Issues to fix first / recommended next steps

1. **Train longer** (≥ 80 epochs, patience 20) and/or with all 4,295 labelled images, ideally on
   a CUDA GPU (Colab), at 640 px. This is the single biggest lever; the scripts support it via flags.
2. **Lower the deployment threshold** after picking it from the F1 curve (`BoxF1_curve.png`).
3. Class-weighted training or oversampling for **transverse cracks**.
4. These don't block the web app: the backend loads whatever weights `MODEL_PATH` points to, so
   a better model can be dropped in later without code changes.

**Decision:** the pipeline works end-to-end on real data, with honest, measured (modest)
detection quality. Proceeding to the web application while YOLO11s trains for the comparison.


## 7. Final model comparison and deployment choice (added after YOLO11s finished)

Same test split, same evaluation script and thresholds (val: conf 0.001 / IoU 0.6; operating
point: conf 0.25 / IoU-match 0.5). Latencies were measured back to back on the idle M1.

| | YOLO11n | YOLO11s | s vs n |
|---|---|---|---|
| Parameters / size | 2.61 M / 5.49 MB | 9.43 M / 19.16 MB | 3.6× / 3.5× |
| Precision (best-F1) | 0.403 | 0.337 | −0.066 |
| Recall (best-F1) | 0.377 | 0.404 | +0.027 |
| **mAP@50** | **0.343** | 0.327 | −0.016 |
| mAP@50:95 | 0.133 | 0.120 | −0.013 |
| conf 0.25: TP / FP / FN | 213 / 168 / 582 | 200 / 141 / 595 | |
| conf 0.25: P / R / F1 | 0.559 / 0.268 / 0.362 | 0.587 / 0.252 / 0.352 | |
| Latency MPS | 11.5 ms | 22.3 ms | 1.9× |
| Latency CPU | 41.1 ms | 80.4 ms | 2.0× |
| Training time (25 epochs) | 57 min | 95 min | 1.7× |

| Class | n: P / R / mAP50 / mAP50-95 | s: P / R / mAP50 / mAP50-95 |
|---|---|---|
| longitudinal_crack | 0.473 / 0.378 / **0.389** / 0.149 | 0.360 / 0.442 / 0.354 / 0.142 |
| transverse_crack | 0.362 / 0.247 / **0.177** / 0.061 | 0.251 / 0.260 / 0.163 / 0.041 |
| alligator_crack | 0.400 / 0.540 / **0.493** / 0.200 | 0.378 / 0.540 / 0.448 / 0.182 |
| pothole | 0.378 / 0.342 / 0.312 / 0.121 | 0.360 / 0.374 / **0.345** / 0.113 |

Artefacts: `outputs/evaluation/model_comparison.{csv,md,png}` and
`outputs/evaluation/yolo11s_rdd/` (curves, confusion matrix, TP/FP/FN examples).

**Is the larger model worth it? No, not in this setting.** YOLO11s costs 3.5× the storage, 2× the
latency and 1.7× the training time, yet is slightly *less* accurate overall. It wins only on
potholes (+0.033 mAP@50) and gets a little more precision at the 0.25 threshold. The overall gap
(0.016 mAP@50) is small enough to be run-to-run noise from a single seed, so the correct
conclusion is *no measurable benefit*. A plausible cause is under-training: YOLO11s's validation
mAP was still rising at the end (0.285 → 0.299 over epochs 22–24), and larger models usually need
longer schedules and more data than our 25 epochs on 2,098 images.

**Decision (9 Dec): deploy YOLO11n** (`model.default_weights: models/yolo11n_rdd.pt`). On 10 Dec it
was superseded by the full640 YOLO11n (section 8). It matches or beats
YOLO11s on accuracy while running at ~87 FPS on the M1 GPU and ~24 FPS on CPU, which suits a
practical monitoring system on modest hardware. YOLO11s stays available via `MODEL_PATH`.

**Final end-to-end check with the deployed model (9 Dec):** CLI pipeline on 5 sample images
(`outputs/samples/final_check`): detection, severity, per-detection Grad-CAM (92–99% of heatmap
mass inside the box), recommendations and verification flags all correct. One image produced
correctly no detection above the threshold. The same image through `POST /api/detect` gave
identical results and was stored with coordinates. All five image URLs returned HTTP 200. The
report appeared on the map with the correct severity colour and filter, the report page showed all
fields and per-detection heatmaps without console errors, and deletion removed the DB rows and files.


## 8. Improvement experiment and promoted final model (10 Dec 2026)

Sections 2–7 showed the baseline was **data- and schedule-limited, not capacity-limited**: YOLO11s
gave no gain. So one improvement experiment kept the YOLO11n architecture and changed the training
recipe. Full design: `ml/experiments/full640/README.md`.

### What changed and what stayed identical

| | Baseline | full640 (deployed) |
|---|---|---|
| Train images | 2,098 (1,876 positive + 222 background) | **3,301** (2,971 + 330) |
| Train boxes (long. / trans. / allig. / pothole) | 1,212 / 324 / 804 / 1,304 | 1,759 / **329** / 1,496 / 2,345 |
| Class balancing | none | **repeat-factor sampling** (LVIS, t = 0.5): transverse images ×2.56; 4,093 samples per epoch |
| Image size | 512 | **640** (RDD India/Czech images are 720/600 px) |
| Epochs / patience | 25 / 10 | **60 / 15** (best epoch 51) |
| Batch | 16 | 8; nominal batch 64 kept via gradient accumulation |

**Identical:**
- YOLO11n and its COCO initialisation
- all 4 classes
- AdamW, lr0 0.00125, cosine schedule (chosen automatically, as before)
- augmentation, seed 42, AMP off
- **the val and test sets, byte for byte**
- the evaluation script and the deployment operating point (conf 0.25, NMS IoU 0.5, IoU-0.5 matching)

**Leakage guard:** every image in the same 25-frame group as a val/test image was excluded from
training (2,400 images).

**Finding while building the dataset:** the baseline's rare-class-aware sampling had already
taken almost every transverse crack in the downloaded data. Only 5 new transverse boxes were
available, so any transverse gain had to come from sampling and resolution, not from new labels.

**Compute:**
- **Smoke test:** 1 epoch on 25% of the data; MPS memory 2.2–2.3 GB, flat; no errors.
- **Full run:** ≈ 4.8 min/epoch, 289 min in total. It was paused once after epoch 43 and resumed
  from `last.pt`; the training script recorded only the resumed segment, so the total was
  corrected by hand.

### Test results (same 452 images)

| | Baseline | **Final (deployed)** | Δ |
|---|---|---|---|
| mAP@50 | 0.343 | **0.417** | +0.074 |
| mAP@50:95 | 0.133 | **0.160** | +0.027 |
| conf 0.25: TP / FP / FN | 213 / 168 / 582 | 310 / 242 / 485 | +97 TP |
| conf 0.25: P / R / F1 | 0.559 / 0.268 / 0.362 | 0.562 / **0.390** / **0.460** | |
| Latency MPS / CPU | 11.5 / 41.1 ms | 16.0 / 54.5 ms | ≈ 1.4× |
| Size | 5.49 MB | 5.51 MB | same |
| Training time | 57 min | 289 min | 5× |

| Class | mAP@50 | Recall @0.25 | Precision @0.25 |
|---|---|---|---|
| longitudinal_crack | 0.389 → 0.450 | 0.27 → 0.39 | 0.65 → 0.57 |
| **transverse_crack** | 0.177 → **0.279** | **0.03 → 0.34** (2 → 25 of 73) | 0.29 → 0.53 |
| alligator_crack | 0.493 → 0.523 | 0.45 → 0.51 | 0.51 → 0.55 |
| pothole | 0.312 → 0.415 | 0.22 → 0.33 | 0.55 → 0.57 |

**Confidence distribution at conf ≥ 0.25** (`conf_analysis.json` in both evaluation folders):

| | Baseline | Final |
|---|---|---|
| Accepted detections | 381 | 552 |
| Mean / median | 0.411 / 0.373 | 0.441 / 0.408 |
| Share in 25–39% | 57% | 47% |
| Precision by range: 25–39 / 40–49 / 50–59 / 60–69 / 70–79% | 0.47 / 0.56 / 0.73 / 0.71 / 0.94 | 0.41 / 0.57 / 0.75 / 0.75 / 0.95 |

The final model's highest score is 0.86. Ranges above 80% hold ≤ 5 detections and are not
interpreted. Confidence is still informative: precision rises with the score.

**Is it beyond noise?** A paired bootstrap that reuses the headline validator's own per-image
match arrays (`ml/experiments/audit/bootstrap_exact.py`). It reproduces metrics.json exactly
before resampling. 2,000 resamples of the 84 25-frame groups give final minus baseline:

| Metric | Difference | 95% CI |
|---|---|---|
| mAP@50 | +0.074 | [+0.043, +0.110] |
| mAP@50:95 | +0.027 | [+0.011, +0.045] |
| Recall @0.25 | +0.122 | [+0.093, +0.152] |
| F1 @0.25 | +0.098 | [+0.068, +0.129] |
| Transverse recall @0.25 | +0.315 | [+0.20, +0.44] |
| Precision @0.25 | +0.003 | [−0.041, +0.045] |

*Superseded:* an earlier bootstrap (`bootstrap_final_vs_baseline.json`) reported +0.091
[+0.058, +0.127]. It used a different matching rule that did not reproduce the headline mAP
(0.3408 / 0.4344), so it is no longer cited (`docs/AUDIT_RESPONSE.md` §2.2).

**Scope of the claim:**
- The bootstrap covers test-set sampling only; training-seed variance was not measured.
- Even its lower bound for mAP@50 (+0.043) is ~2.7× the n-vs-s gap (0.016).
- **Four factors changed together, so the gain cannot be attributed to any one of them.**

One partial hint: the final weights run at 512 px still reach mAP@50 0.406 and mAP@50:95 0.154.
So most of the gain is in the trained weights (data, schedule, sampling, training resolution), not
in the inference resolution.

### Explainability on the final model

Corrected deletion test v2 (`outputs/evaluation/yolo11n_rdd_full640/xai_v2/summary.json`; 40 test
images, 66 detections). Relative drop of the raw detection score after greying out the top k% of
pixels:

| k | Grad-CAM (HiResCAM) | Box-matched random | EigenCAM | Global random |
|---|---|---|---|---|
| 1% | **0.95** [0.88, 0.99] | 0.78 [0.69, 0.85] | 0.13 | 0.04 |
| 3% | **1.00** | 0.94 | 0.18 | 0.11 |
| 10% | **1.00** | 0.98 | 0.38 | 0.27 |

- **Detection no longer reported at 0.25** after deleting 1%: Grad-CAM 97%, box-matched random 87%,
  global random 11%.
- **Paired Grad-CAM − box-matched random:** +0.17 [+0.10, +0.25] at 1%; +0.06 at 3%; +0.02 at 10%.
  All are significant (Wilcoxon p < 1e-7), but small beyond 1%.
- **Conclusion:** the heatmaps point reliably at the detected region, but within the box they are
  only weakly better than random. The previously reported "100% removal, 0.42 vs 0.12" came from a
  thresholding bug that greyed out the whole image, and is withdrawn.
- **Heatmap mass in the box:** 88%. **Localisation:** after Grad-CAM deletion of 1%, the best
  remaining box has mean IoU 0.35 with the original. The detection is removed, not shifted.

### Qualitative outputs and app check

The deployed model regenerated `outputs/predictions`, `outputs/explanations` and
`outputs/samples`. The baseline versions are archived in `outputs/baseline_yolo11n/`. New demo
image `demo_images/India_005612.jpg`: Alligator Crack 0.74 → High → urgent, plus Pothole 0.54 →
Low; both are true positives. `Czech_002041` shows a correctly detected transverse crack (0.41).

End-to-end UI check (10 Dec), all through the real UI:
- upload with coordinates → saved report with both detections, severity traces, per-detection
  heatmaps (94% / 93% in box) and suggestions
- history row, map marker and popup, and a report page with 14 images, none broken
- no console errors, no server errors

The demo database was re-seeded with the same 12 images and coordinates, using seed 7. 11 of 12
images now have detections, versus 8 with the baseline.

### Decision

**Promote full640 as the deployed model** (`model.default_weights:
models/yolo11n_rdd_full640.pt`, inference at 640 px):
- **gains:** +0.07 mAP@50, +0.12 recall, and transverse cracks go from unusable to on par at the
  operating point; precision is unchanged
- **costs:** ~1.4× inference latency (still ≈ 62 FPS on the M1 GPU, ≈ 18 FPS on CPU), the same
  model size, and 5× training time

**The baseline stays fully reproducible:**
- weights: `models/yolo11n_rdd.pt`, unchanged
- frozen config: `ml/experiments/baseline512/`
- results: `outputs/evaluation/yolo11n_rdd/`
- archived outputs: `outputs/baseline_yolo11n/`

## 9. Post-audit checks (10 Dec 2026, no retraining)

Full details are in `docs/AUDIT_RESPONSE.md`. In short:
- **Bootstrap:** exact-convention bootstrap, ΔmAP@50 +0.074 [+0.043, +0.110] (frame-group
  resampling). Both countries improve separately.
- **XAI:** the deletion-test bug is fixed (see above). The CAM is correctly named HiResCAM-style;
  detection-to-anchor association is now one-to-one (1 collision in 552 detections before).
- **Threshold, chosen on val:** 0.16 maximises F1 (test 0.475 vs 0.460 at 0.25, with 85% more false
  alarms).
- **Calibration:** scores are under-confident (test ECE 0.12, Platt-scaled 0.05).
- **Deployment unchanged:** neither the threshold nor calibration was changed in the app.
- **Severity:** thresholds confirmed as p50/p85 of the baseline training boxes. They are kept
  frozen; the deployed training set shifts the linear-crack p85 from 0.36 to 0.39.
- **Reproducibility:**
  - `requirements-lock.txt`;
  - the checkpoint is verified as the best-val-mAP@50:95 epoch;
  - 13 new tests (XAI deletion, overlapping detections, missing XAI, dataset leakage).
