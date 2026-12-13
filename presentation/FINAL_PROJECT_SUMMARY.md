# Final project summary

**Explainable AI-Based Road Damage Detection, Severity Assessment, Maintenance Recommendation and Geospatial Mapping**

All numbers in this document come from the project's own result files: `outputs/evaluation/`,
`outputs/experiments/full640/`, and the `stats.json` of both datasets. Test-set numbers refer to the
held-out test split (452 images, 795 annotated boxes). It was never used for training or model
selection, and it is identical for every model.

**Three trained models appear below:**
- the **baseline YOLO11n** (512 px, 25 epochs, 2,098 training images);
- **YOLO11s**, trained with the same recipe;
- the **final YOLO11n**, which is deployed: "full640", 640 px, 60 epochs, 3,301 training images
  with oversampling.

The final model was promoted on 10 Dec 2026. The baseline is kept unchanged as the documented
comparison point.

---

## 1. Project objective

Build and evaluate a complete, working prototype that takes a road photo and:

1. detects road damage (three crack types and potholes) with a lightweight deep-learning detector,
2. explains each detection visually with a heatmap,
3. estimates severity (Low / Medium / High) with transparent rules,
4. suggests a maintenance action,
5. stores the result with optional GPS coordinates and shows it on an interactive map and in a history.

**Research question.** How effectively can a lightweight computer-vision model detect road damage
while staying fast and interpretable enough for a practical road-monitoring system?

**Secondary question.** What trade-off exists between detection accuracy and inference speed for
lightweight road-damage detection models?

## 2. Problem statement

Road condition surveys are usually manual: inspectors drive or walk the network and record defects
by eye. This is slow, expensive and infrequent, so damage is often found late, when repairs cost
more. Dash-cam images are cheap to collect, but nobody can review them all manually. An automated
system must be:

* **accurate enough** to be useful as a screening tool,
* **fast and small** enough to run on ordinary hardware,
* **interpretable**, so a human can check *why* something was flagged before acting on it.

## 3. Dataset and classes

* **RDD2022** (Arya et al., Crowdsensing-based Road Damage Detection Challenge; CC BY 4.0).
  Dash-cam / smartphone images from several countries with bounding-box labels.
* Countries used: **Czech Republic and India**, 10,535 labelled source images in total. Only these
  two country archives were extracted from the 13 GB release via HTTP range requests (784 MB).
* Four classes (RDD codes):

| RDD code | Class | Description |
|---|---|---|
| D00 | longitudinal_crack | crack parallel to the driving direction |
| D10 | transverse_crack | crack across the lane |
| D20 | alligator_crack | interconnected "fatigue" cracking |
| D40 | pothole | bowl-shaped hole in the surface |

Other RDD labels (D44 white-line blur, D43 crosswalk blur, D50 manhole, D01, D11) are dropped
because they are not road damage in our scope.

## 4. Preprocessing and splitting

* **Conversion:** Pascal VOC XML → YOLO format (normalised `class cx cy w h`). Boxes smaller than
  4 px are removed.
* **Subset:** 3,000 images (2,700 with damage, 300 background images as hard negatives), chosen
  for the laptop's disk and training-time budget.
* **Rare-class-aware sampling:** images are drawn with probability inversely proportional to the
  frequency of the rarest class they contain (Efraimidis–Spirakis weighted sampling), so the rarer
  transverse cracks are not swamped.
* **Leak-free split:** RDD images are consecutive dash-cam frames, so neighbouring frames are near
  duplicates. The 70/15/15 split is made by **groups of 25 consecutive frames per country**, which
  keeps near-duplicates from appearing in both training and test.
* **Verification:** `ml/verify_dataset.py` checks every image/label pair, class id and coordinate
  range, and found **0 integrity problems**.

| Split | Images | Background | Longitudinal | Transverse | Alligator | Pothole |
|---|---|---|---|---|---|---|
| Train | 2,098 | 222 | 1,212 | 324 | 804 | 1,304 |
| Val | 450 | 43 | 277 | 64 | 199 | 266 |
| Test | 452 | 35 | 267 | 73 | 174 | 281 |

**Final model's training set** (`ml/prepare_experiment_dataset.py`, `data/processed/rdd_full640`):
- **Val and test** are byte-identical copies of the sets above.
- **Train** keeps all 2,098 baseline training images, adds the 1,095 remaining labelled images
  *with damage*, and tops background images up to the same 10% share (+108).
- **Leakage guard:** all 2,400 frames that share a 25-frame group with a val or test image are
  excluded.

| Train set | Images | Background | Longitudinal | Transverse | Alligator | Pothole |
|---|---|---|---|---|---|---|
| Baseline | 2,098 | 222 | 1,212 | 324 | 804 | 1,304 |
| Final | 3,301 | 330 | 1,759 | **329** | 1,496 | 2,345 |
| Final, per epoch after repeat-factor sampling | 4,093 samples | | 2,232 | **838** | 1,741 | 2,836 |

The baseline's rare-class-aware sampling had already used almost every transverse crack in the
downloaded data; the rest added only 5. So the transverse class was addressed by
**repeat-factor sampling** (Gupta et al., LVIS, CVPR 2019): with threshold t = 0.5, an image
containing class c is repeated r_c = max(1, √(t / f_c)) times per epoch, where f_c is the share of
training images containing c. This repeats transverse-crack images ×2.56 and the other classes
×1.13–1.19, with stochastic rounding.

## 5. Training setup (baseline and final model)

* **Model:** Ultralytics **YOLO11n**, a one-stage, anchor-free detector with 2.61 M parameters.
* **Transfer learning:** start from COCO-pretrained weights; the backbone and neck are reused, the
  detection head is re-initialised for 4 classes, and the whole network is fine-tuned.
| Setting | Baseline YOLO11n | **Final YOLO11n (deployed)** |
|---|---|---|
| Training images | 2,098 | 3,301 + repeat-factor sampling |
| Input size | 512 px | **640 px** (≈ native 600–720 px) |
| Batch (nominal) | 16 (64) | 8 (64, via gradient accumulation) |
| Epochs / early-stopping patience | 25 / 10 | 60 / 15 (best epoch 51) |
| Optimizer, schedule | auto → AdamW lr0 0.00125, cosine | identical |
| Augmentation, mosaic off for last 5 epochs, seed 42, AMP off | ✓ | identical |
| Training time (Apple M1) | ≈ 57 min | ≈ 289 min (≈ 4.8 min/epoch) |
| Config | `ml/experiments/baseline512/config.yaml` (frozen) | `ml/configs/config.yaml` |

* **Hardware:** Apple M1 (8 GB) GPU via PyTorch MPS, AMP off; AMP on MPS was ~3× slower.
* **Baseline:** trained at 512 px because 640 px at batch 16 ran out of memory.
* **Final model:** at 640 px with batch 8 it uses ~2.3 GB of GPU memory, measured in a smoke test
  before the full run.
* **Baseline was under-trained:** its validation mAP@50 was still near its peak at the end
  (0.310 → 0.318 → 0.314 over epochs 23–25).
* **Final model plateaued:** its validation mAP@50 levelled off around 0.41 from epoch ~47.

## 6. Baseline comparison: YOLO11n vs YOLO11s (same 512 px / 25-epoch recipe)

YOLO11s (9.43 M parameters) was trained with **identical data, settings and seed** (batch 8 with
gradient accumulation to the same effective batch of 64). Both models were evaluated with the same
script and thresholds on the same test split. Latencies were measured back to back on the same idle
Apple M1 (end-to-end `predict()`, batch 1, including pre- and post-processing).

| Test-split metric | **Baseline YOLO11n** | YOLO11s |
|---|---|---|
| Parameters / file size | **2.61 M / 5.49 MB** | 9.43 M / 19.16 MB |
| mAP@50 | **0.343** | 0.327 |
| mAP@50:95 | **0.133** | 0.120 |
| Precision / recall (best-F1 point) | **0.403** / 0.377 | 0.337 / **0.404** |
| At confidence 0.25: P / R / F1 | 0.56 / **0.27** / **0.36** | **0.59** / 0.25 / 0.35 |
| Latency, M1 GPU | **11.5 ms** (≈ 87 FPS) | 22.3 ms (≈ 45 FPS) |
| Latency, M1 CPU | **41.1 ms** (≈ 24 FPS) | 80.4 ms (≈ 12 FPS) |
| Training time | **57 min** | 95 min |

| mAP@50 per class | YOLO11n | YOLO11s |
|---|---|---|
| Longitudinal crack (267 test boxes) | **0.389** | 0.354 |
| Transverse crack (73) | **0.177** | 0.163 |
| Alligator crack (174) | **0.493** | 0.448 |
| Pothole (281) | 0.312 | **0.345** |

The three-model figure is `presentation/figures/model_comparison.png`. The baseline-era two-model plot is kept in `outputs/evaluation/model_comparison_n_vs_s.png`.

## 7. Why YOLO11n and not YOLO11s, and how the final model was obtained

* **No accuracy benefit from the larger model.** YOLO11s scored 0.016 lower on mAP@50 and was
  better only on potholes. A gap this small from one training run per model is within normal
  run-to-run variation, so the correct conclusion is "no measurable benefit", not "n is better".
* **Clear cost of the larger model:** 3.5× file size, ~2× latency on both GPU and CPU, and 1.7×
  training time.
* **Practical deployment:** YOLO11n still runs at ~24 FPS on a laptop CPU, which matters for
  low-cost monitoring hardware.
* **Probable reason YOLO11s didn't win:** larger models usually need more epochs and more data.
  YOLO11s's validation mAP was still rising at the end (0.285 → 0.299 over epochs 22–24), so the
  25-epoch, 2,098-image budget limited it more than YOLO11n.

**Diagnosis.** Since a bigger network did not help, the baseline was limited by **data and
training**, not by capacity. So one improvement experiment kept YOLO11n and changed the training
recipe, with four changes at once (`ml/experiments/full640/README.md`):
- more data;
- repeat-factor sampling;
- 640 px input;
- 60 epochs.

### 7.1 Final model vs baseline (same 452 test images, same evaluation settings)

| Test-split metric | Baseline YOLO11n | **Final YOLO11n (deployed)** | Δ |
|---|---|---|---|
| mAP@50 | 0.343 | **0.417** | +0.074 |
| mAP@50:95 | 0.133 | **0.160** | +0.027 |
| At conf 0.25: TP / FP / FN | 213 / 168 / 582 | 310 / 242 / 485 | +97 found |
| At conf 0.25: precision / recall / F1 | 0.559 / 0.268 / 0.362 | 0.562 / **0.390** / **0.460** | |
| Latency, M1 GPU / CPU | 11.5 / 41.1 ms | 16.0 / 54.5 ms | ≈ 1.4× |
| File size | 5.49 MB | 5.51 MB | same |
| Training time | 57 min | 289 min | 5× |

| Per class | mAP@50 baseline → final | Recall @0.25 baseline → final |
|---|---|---|
| Longitudinal crack (267) | 0.389 → **0.450** | 0.27 (71) → **0.39 (103)** |
| Transverse crack (73) | 0.177 → **0.279** | 0.03 (2) → **0.34 (25)** |
| Alligator crack (174) | 0.493 → **0.523** | 0.45 (79) → **0.51 (88)** |
| Pothole (281) | 0.312 → **0.415** | 0.22 (61) → **0.33 (94)** |

**Confidence distribution** of accepted detections (conf ≥ 0.25):

| | Baseline | Final |
|---|---|---|
| Accepted detections | 381 | 552 |
| Mean / median confidence | 0.411 / 0.373 | 0.441 / 0.408 |
| Share in 25–39% | 57% | 47% |

Precision rises with confidence for both models. For the final model it is 0.41 in 25–39%, 0.57 in
40–49%, 0.75 in 50–69% and 0.95 in 70–79%. Figure: `presentation/figures/confidence_ranges.png`.

**Statistical check.** A paired bootstrap that reuses the exact per-image matches behind the
headline metrics (it reproduces 0.343 / 0.417 exactly) gives these final-minus-baseline
differences. It uses 2,000 resamples of 25-frame groups, so correlated frames stay together.

| Metric | Difference | 95% CI |
|---|---|---|
| mAP@50 | +0.074 | [+0.043, +0.110] |
| mAP@50:95 | +0.027 | [+0.011, +0.045] |
| Recall @0.25 | +0.122 | [+0.093, +0.152] |
| F1 @0.25 | +0.098 | [+0.068, +0.129] |
| Transverse recall @0.25 | +0.315 | [+0.20, +0.44] |
| Precision @0.25 | +0.003 | [−0.041, +0.045] |

The improvement is beyond test-sampling noise, and it comes from **finding more damage at the same
precision**. It holds in the Czech and the Indian test images separately: mAP@50 +0.063
[+0.017, +0.106] and +0.053 [+0.026, +0.088].

An earlier bootstrap reported +0.091. It used a different matching rule that did not reproduce
the headline mAP, and was replaced after an independent audit (`docs/AUDIT_RESPONSE.md`).

**What cannot be claimed:**
- *Which* change caused the gain: data, sampling, resolution and schedule changed together, and
  there is no ablation.
- Anything about training-seed variance: there was one run per recipe.

One partial indication: the final weights run at 512 px still reach 0.406 mAP@50, so most of the
gain lies in the trained weights rather than in the inference resolution.

**Decision.** Promote the final model: +0.07 mAP@50 and +0.12 recall, and transverse cracks go
from unusable to on par at the operating point, for ~1.4× latency (still ≈ 62 FPS GPU / 18 FPS
CPU) and an unchanged file size.
- It is configured in `ml/configs/config.yaml` (`model.default_weights:
  models/yolo11n_rdd_full640.pt`, inference at 640 px). The backend, CLI, evaluation scripts and
  tests all read it from there, and a test guards it. `models/FINAL_MODEL.md` gives the SHA-256
  checksums.
- The baseline remains reproducible with the frozen config `ml/experiments/baseline512/`.

## 8. Grad-CAM method (adapted for object detection)

**Why not plain Grad-CAM?** Grad-CAM was designed for classifiers: it backpropagates *one* class
score to a convolutional layer, weights each feature channel by its average gradient, and shows
where the weighted activations are high. A detector differs:

* it outputs thousands of candidate boxes, each with its own class scores,
* the final boxes come from **non-maximum suppression (NMS)**, which is not differentiable,
* averaging gradients over the image mixes evidence from *all* objects.

**Our detection-targeted Grad-CAM** (in the spirit of ODAM, Zhao et al. 2023), implemented in
`ml/roaddamage/explainability.py`:

1. Run YOLO and keep the final post-NMS detections.
2. For each detection, find the **raw candidate (anchor) that produced it**: the one maximising
   IoU × class probability, assigned one-to-one so that overlapping detections never share an
   anchor. Over all 552 test detections, the median IoU is 0.999 and 99.6% have IoU ≥ 0.95,
   because the explainer reproduces Ultralytics' letterbox padding.
3. Take that candidate's **class logit** (pre-sigmoid score) as the target.
4. Backpropagate it to the three neck feature maps feeding the detection head (P3, P4, P5: strides 8, 16, 32).
5. On each level, compute **ReLU(Σ_channels gradient × activation)**, the element-wise HiResCAM
   rule. This keeps the map specific to this one detection, unlike channel-averaged Grad-CAM.
6. Normalise, upsample to image size, average the three levels and remove the letterbox padding.

The result is **one heatmap per detection** plus a combined map. The UI can switch between them.

## 9. Grad-CAM faithfulness: deletion test (corrected v2)

A heatmap can look plausible without reflecting what the model uses. We tested this with
`ml/evaluate_explainability.py` on 40 test images per model: 66 detections for the final model,
49 for the baseline.

* For each detection, grey out exactly **1, 3, 5, 10 and 20%** of the image, ranked by the heatmap.
* Re-run the model and measure the **raw detection score** (no NMS or cut-off), whether the
  detection is still reported at 0.25, and the IoU of the best remaining box.
* Compare four maps:
  - detection Grad-CAM;
  - EigenCAM;
  - a **global random** smooth map;
  - a **box-matched random** map, which deletes the same number of pixels inside and outside the
    box as Grad-CAM. This is the strict control.

Final model, relative drop of the raw score (95% CI over images):

| Deleted | Grad-CAM | Box-matched random | EigenCAM | Global random |
|---|---|---|---|---|
| 1% | **0.95** [0.88, 0.99] | 0.78 [0.69, 0.85] | 0.13 | 0.04 |
| 3% | **1.00** | 0.94 | 0.18 | 0.11 |
| 10% | **1.00** | 0.98 | 0.38 | 0.27 |

* **Strong against weak controls:** after deleting 1%, the detection is gone at 0.25 in 97% of
  cases, vs 11% for global random.
* **Small but significant against the strict control:** +0.17 [+0.10, +0.25] at 1%, +0.06 at 3%,
  ≈ +0.02 at 10%.
* **Conclusion:** the heatmaps reliably point at the detected region, but within the box they are
  only weakly better than random. The baseline shows the same pattern.
* **EigenCAM was rejected:** it is close to random, because it shows the dominant image structure
  (sky, trees, vehicles).
* **Correction:** an earlier version reported "removes the detection in 100% of cases, 0.42 vs 0.12
  for random". A thresholding bug had greyed out the whole image, so that result is withdrawn
  (`outputs/evaluation/XAI_V1_INVALID.md`).
* **Name:** the per-detection rule is mathematically **HiResCAM**; "Grad-CAM" is used as the family
  name. Heatmaps show where the model's evidence is concentrated; they are not proof of causal
  reasoning.

Figure: `presentation/figures/xai_deletion_test.png`.

## 10. Severity estimation

Rule-based and configurable (`ml/configs/severity.yaml`, `ml/roaddamage/severity.py`):

* **Road region:** the lower 60% of the frame (`road_region_fraction: 0.6`) approximates the visible
  road in a forward-facing dash-cam view.
* **Metric per damage type:**
  * pothole and alligator crack → **area_ratio** = box area / road-region area
  * longitudinal and transverse crack → **length_ratio** = max(box width / image width, box height / road-region height)
* **Thresholds from data, not hand-picked:** the Low/Medium and Medium/High boundaries are the
  **median (p50) and 85th percentile (p85)** of that metric over the ground-truth boxes
  (`ml/analyze_box_sizes.py`). So "High" means *among the largest ~15% of that defect type in the dataset*.

| Class | Metric | Low | Medium | High |
|---|---|---|---|---|
| Pothole | area_ratio | < 0.013 | 0.013 – 0.063 | ≥ 0.063 |
| Alligator crack | area_ratio | < 0.14 | 0.14 – 0.32 | ≥ 0.32 |
| Longitudinal / transverse crack | length_ratio | < 0.24 | 0.24 – 0.36 | ≥ 0.36 |

* **Cluster escalation:** if a defect has ≥ 2 other defects within 25% of the image diagonal, its
  level rises by one step (dense damage suggests a weaker pavement).
* **Confidence does not change severity.** Detections below 0.40 confidence are flagged
  **"verify manually"** instead.
* Every result carries its basis (metric value and thresholds), and the UI shows it.
* **Severity is the apparent extent in the image**, not engineering severity.
* **Threshold provenance:** the thresholds are the p50/p85 of the *baseline* training boxes. They
  are kept frozen so that baseline and final reports are comparable. On the deployed model's
  training set the values are very similar, except the linear-crack p85, which would be 0.39
  instead of 0.36.

## 11. Maintenance recommendation logic

A transparent lookup table (`ml/configs/recommendations.yaml`): damage group × severity →
action + priority. Longitudinal and transverse cracks share the "linear crack" rules.

| | Low | Medium | High |
|---|---|---|---|
| **Pothole** | Monitor and schedule minor patching (routine) | Localized asphalt patching: cut, clean, fill and compact (planned) | Urgent patching and inspection of surrounding pavement and base layer (urgent) |
| **Linear crack** | Crack sealing to prevent water ingress (routine) | Crack sealing plus a pavement condition inspection (planned) | Consider resurfacing; a structural inspection may be required (urgent) |
| **Alligator crack** | Seal and monitor; fatigue cracking tends to progress (planned) | Partial-depth patching and inspection of drainage / base condition (planned) | Full-depth repair or resurfacing; structural inspection recommended (urgent) |

Every output is labelled **"Suggested maintenance action"** with a disclaimer that it is not a
professional engineering diagnosis. The report's overall priority is the most urgent of its detections.

## 12. FastAPI backend

`backend/app/`. Python, FastAPI, Pydantic, SQLAlchemy.

| Endpoint | Purpose |
|---|---|
| `GET /health` | status, whether the model is loaded, model path, database status |
| `GET /api/model` | model and XAI method information |
| `POST /api/detect` | upload an image (+ optional latitude/longitude) → full analysis, saved as a report (201) |
| `GET /api/reports` | list with filters (severity, damage type, has location) and pagination |
| `GET /api/reports/{id}` | full report with all detections and image URLs |
| `DELETE /api/reports/{id}` | delete the report, its detections and its image files |
| `GET /api/statistics` | dashboard aggregates |

* Uses the **same `roaddamage` Python package** as the evaluated ML scripts, so the web app runs
  exactly the code that was evaluated.
* The model is loaded once at startup with a warm-up pass. Inference is serialised with a lock
  because Grad-CAM uses autograd on a shared model.
* **Validation:** file type, size limit (15 MB), decodable image, dimensions (32–8000 px), and
  coordinate ranges. Errors return readable 422 / 404 / 503 responses.
* **No fake predictions:** if the model file is missing, `/health` says so and `/api/detect` returns 503.
* Images (original, annotated, combined heatmap, per-detection heatmaps) are saved to
  `backend/storage/` and served at `/media/...`.

## 13. SQLite database

SQLAlchemy 2 models, normalised one-to-many:

* **`road_damage_reports`:** one row per uploaded image. Image paths, size, latitude/longitude,
  created_at (UTC), model name, timings, plus denormalised summary fields (overall severity,
  priority, primary damage type, number of detections, max confidence) for fast list and map queries.
* **`detections`:** one row per detected defect, with a foreign key to the report
  (`ON DELETE CASCADE`). Class, confidence, bounding box (x1, y1, x2, y2), severity and its basis,
  verification flag, recommendation and priority, explanation image path, and the share of heatmap
  mass inside the box.

## 14. React frontend

React 18 + Vite, React Router, plain CSS (`frontend/`):

* **Dashboard:** totals, detections by type, severity distribution, recent reports.
* **Analyze:** image upload with preview, latitude/longitude fields, **Use Current Location**
  (browser geolocation), **Analyze Road**.
* **Report view:** summary card; **Original / Detection / Explanation** side-by-side or single
  view; buttons to show the heatmap of **each individual detection**; per-detection cards with
  confidence, box, severity basis, heatmap-in-box share and the suggested action; disclaimer; location map.
* **History:** table with thumbnails, filters by severity and type, link to each report, delete with confirmation.
* Responsive down to phone width; a print view for reports.

## 15. Leaflet / OpenStreetMap integration

* **Leaflet** via react-leaflet with **OpenStreetMap** tiles (attribution shown).
* One circle marker per report with coordinates, **coloured by worst severity**: red High,
  orange Medium, green Low, grey no damage.
* Filter buttons (All / High / Medium / Low / No damage); the map zooms to fit the visible markers.
* The popup shows damage type, severity, confidence, number of detections, timestamp, thumbnail
  and a link to the full report.
* **Coordinates** come from manual entry or the browser's geolocation. RDD2022 images carry no
  GPS, so the demo reports use **illustrative coordinates** in the respective country (Prague,
  Brno, Delhi), and the docs label them as such.

## 16. Final results

* **Working end-to-end system.** Upload → detection → severity → per-detection Grad-CAM →
  suggestion → saved report → history → map → report page. Re-verified in the browser with the
  promoted model on 10 Dec 2026, with no console or backend errors.
* **Detection (final YOLO11n, test):**
  - mAP@50 **0.417**, mAP@50:95 **0.160** (baseline 0.343 / 0.133)
  - best class: alligator crack (0.523); weakest: transverse crack (0.279, baseline 0.177)
* **At the deployed threshold (conf 0.25):** 310 true positives, 242 false positives, 485 missed.
  That is precision 0.56, **recall 0.39**, F1 0.46 (baseline: 0.56 / 0.27 / 0.36). Transverse
  cracks found: **25 of 73** (baseline 2).
* **Gain is beyond noise:** ΔmAP@50 +0.074 with 95% CI [+0.043, +0.110] (paired frame-group
  bootstrap). It comes from a package of four changes, not attributed to any one of them.
* **Speed:** 16.0 ms per image on the M1 GPU, 54.5 ms on CPU (baseline 11.5 / 41.1). Model size 5.5 MB.
* **Explainability (final model):** deleting 1% of the image where Grad-CAM points drops the
  detection score by 95%, vs 4% for random. A random deletion of the same pixels-in-box count drops
  it by 78%, so the heatmaps locate the region but are only weakly specific within it.
* **Model comparisons:**
  - YOLO11s gave no accuracy gain over the baseline at 2× latency and 3.5× size.
  - More data and training on the same YOLO11n gave +0.07 mAP@50 at 1.4× latency.
* **Software quality:** 57 automated tests (severity, recommendations, API, database, real-model
  upload cycle, deployed-model guard, XAI deletion and anchor association, dataset leakage) and a
  successful frontend production build.

**Answers to the research questions.**
1. A 2.6 M-parameter model reaches **0.42 mAP@50** on a difficult two-country benchmark, trained
   on a laptop. It runs in real time (16 ms GPU / 55 ms CPU). Its explanations reliably point at the
   detected region, but only weakly at specific pixels within it. Recall (0.39) is too low for autonomous inspection, so it is suitable as a
   **screening aid with human verification**.
2. Moving from n to s **doubled latency and tripled size with no accuracy gain**. Improving the
   *training* of the small model (more data, sampling, 640 px, longer schedule) gave +0.07 mAP@50
   for 1.4× latency. In this data-limited regime, accuracy is bought more cheaply with data and
   training than with model size.

## 17. Limitations

* **Moderate recall** (0.39 at conf 0.25): most small, distant or faint defects are still missed.
  Transverse cracks improved to 25 of 73 but remain the weakest class (mAP@50 0.28), with only 329
  labelled training boxes available.
* **Low-confidence detections:** 47% of accepted detections score 0.25–0.39, where precision is
  0.41. The app flags detections below 0.40 for verification.
* **No factor attribution:** the final model's gain comes from four simultaneous changes. One run
  per recipe means training-seed variance is unmeasured; the bootstrap covers test-set sampling
  only.
* **Compute-limited:** an 8 GB laptop, YOLO11n, 3,301 training images.
* **Domain:** only Czech and Indian images; other countries, cameras and weather may differ.
* **Bounding boxes** describe thin or diagonal cracks poorly; nested duplicate boxes of the same class can occur.
* **Severity is a relative image-based scale:** no depth (important for potholes), no perspective
  correction (near defects look bigger), a fixed "lower 60% = road" assumption, and **not
  validated** against engineering measurements.
* **Recommendations** are prototype rules, not a civil-engineering assessment.
* **Explanations** are coarse (finest resolution stride 8) and show model evidence, not causal proof.
* **Location** comes from manual entry or the device position. EXIF GPS is not read, and demo
  coordinates are illustrative.
* **System:** a single-user SQLite prototype with no authentication or rate limiting (localhost
  only).
* **Evaluation scope:** the test split is a within-dataset hold-out (Czech + India). There is no
  cross-country test.
* **Confidence:** 0.25 is the untuned default. On validation, 0.16 maximises F1 (test F1 0.475 vs
  0.460, with 85% more false alarms). The scores are under-confident (test ECE 0.12; 0.05 after
  Platt scaling fitted on val). Neither change is deployed.
* **Explanations:** they reliably point at the detected region, but within the box a random
  deletion is almost as damaging, so pixel-level specificity is not established.

## 18. Future improvements

1. **Ablation and seeds** (ranked in `docs/AUDIT_RESPONSE.md` §3). First: the baseline recipe at 60
   epochs, and full640 without oversampling (≈ 6 h on the laptop). Then seeds and a
   leave-one-country-out test.
2. **More data for rare classes:** add RDD2022 countries rich in transverse cracks (e.g. Japan) on
   a CUDA GPU. Choose the threshold by the cost of misses vs false alarms, using validation data.
3. **Instance segmentation** (e.g. YOLO11-seg) for real crack length and area, and **road
   segmentation** instead of the fixed lower-60% region.
4. **Perspective correction** (camera calibration / homography) and monocular depth for pothole depth.
5. **Validate severity and recommendations** with pavement engineers and survey data (e.g. PCI).
6. **Stricter XAI evaluation:** beyond the box-matched control, use smaller deletion fractions,
   insertion curves, blur instead of grey, and a comparison with D-RISE.
7. **Production features:** EXIF GPS, video processing with de-duplication, authentication,
   PostgreSQL/PostGIS, and PDF/GeoJSON export for maintenance planning.
