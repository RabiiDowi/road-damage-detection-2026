# Professor Q&A sheet

Short answers first; add the detail only if asked. All numbers come from this project's result
files (test split: 452 images, 795 boxes, unless stated otherwise).

"Final model" means the deployed YOLO11n trained with the full640 recipe. "Baseline" means the
original YOLO11n: 512 px, 25 epochs, 2,098 training images.

---

## Models and metrics

**Why YOLO?**
YOLO is a one-stage detector: a single forward pass predicts boxes and classes for the whole
image, so it is fast enough for real-time use. It has a strong accuracy/speed balance, COCO
pretrained weights for transfer learning, mature tooling (training, evaluation, export), and YOLO
variants are widely used in road-damage work such as the RDD/CRDDC challenges. Two-stage detectors
(e.g. Faster R-CNN) are usually slower and heavier, which conflicts with our "lightweight and
practical" research question.

**Why YOLO11n?**
It is the smallest model of the current Ultralytics generation (2.6 M parameters, 5.5 MB). Our
research question is about *lightweight* detection, and it had to train on an 8 GB laptop. We
tested whether a bigger model (YOLO11s) is worth it, and it wasn't. We then improved the *training*
of YOLO11n instead, and that did help.

**Why did YOLO11s not improve performance?**
With the baseline recipe it scored mAP@50 0.327 vs 0.343 for the baseline YOLO11n, and was better only on potholes
(0.345 vs 0.312). Likely reasons:
1. **Training budget:** larger models need more epochs and data to reach their potential. YOLO11s
   was still improving at the end (val mAP@50 0.285 → 0.299 over epochs 22–24), while we stopped at
   25 epochs on 2,098 training images.
2. **Noise:** one run per model. A 0.016 difference is within normal run-to-run variation, so we
   say "no measurable benefit" rather than "YOLO11n is better".
3. **The task's bottleneck isn't capacity:** many errors are small, distant, faint defects at
   512 px, and label ambiguity. A bigger model doesn't fix low resolution or inconsistent labels.

**What did you change from the baseline to the final model?**
Four things, together, on the same YOLO11n network:
1. **More data:** 3,301 instead of 2,098 training images, +63% boxes. Frames within 25 of any
   val/test frame were excluded.
2. **Repeat-factor sampling** (LVIS, Gupta et al. 2019): transverse-crack images shown ~2.6× per epoch.
3. **640 px** input instead of 512 (the source images are 600–720 px).
4. **60 epochs** with early stopping (best epoch 51) instead of 25.

Unchanged: the test and val images (byte-identical), classes, optimizer and learning rate,
augmentation, seed, evaluation script and the 0.25 threshold.

**How much better is the final model, and is that real?**
* mAP@50 0.343 → **0.417**; mAP@50:95 0.133 → 0.160.
* At conf 0.25: recall 0.27 → **0.39**, precision 0.56 → 0.56, F1 0.36 → 0.46. That is 310
  instead of 213 correct detections.
* A paired bootstrap that reuses the exact matches behind the headline metric (it reproduces
  0.343 / 0.417 exactly). It resamples the 84 groups of 25 consecutive frames, so correlated frames
  stay together, 2,000 times:

  | Difference | Point | 95% CI |
  |---|---|---|
  | ΔmAP@50 | +0.074 | [+0.043, +0.110] |
  | ΔmAP@50:95 | +0.027 | [+0.011, +0.045] |
  | Δrecall | +0.122 | [+0.093, +0.152] |
  | ΔF1 | +0.098 | [+0.068, +0.129] |
  | Δprecision | +0.003 | [−0.041, +0.045] |

  The gain also holds in the Czech and the Indian test images separately. It is not test-set luck.

**Why did an earlier version say +0.09?**
The first bootstrap re-implemented the matching (greedy by confidence). It did not reproduce the
headline mAP exactly (0.341 / 0.434), and that rule happened to favour the final model. An
independent audit flagged the mismatch. We traced the cause to the matching rule (not NMS or batch
size) and replaced it with an exact-convention bootstrap. The improvement is positive under every
convention (+0.068 to +0.097); the headline convention gives +0.074.
* The bootstrap does **not** cover training-seed variance; there was one run per recipe.

**Which of the four changes caused the improvement?**
**We can't say**, and we don't claim to. All four changed together, so the experiment shows the
*package* works, not which part. One partial hint: the final weights run at 512 px still score
0.406 mAP@50, so most of the gain is in the trained weights rather than in the inference
resolution. Isolating the factors needs an ablation, e.g. the same run without oversampling (about
5 h each on this laptop). That is listed as future work.

**Why only one improvement experiment?**
Each full run takes about 5 hours on the laptop. We spent the budget on one well-controlled
experiment, with a smoke test, identical val/test, a leakage guard and a statistical comparison,
rather than many uncontrolled ones.

**Why not train YOLO11s with the new recipe as well?**
It could help, but there is no evidence yet that capacity is the limit: with the old recipe,
YOLO11s gave no gain. It would also cost ~2× the training time (≈ 10 h here) and ~2× inference
latency. With a fixed compute budget, the ablation of the data/training changes is the more
informative next run. YOLO11s with the full640 recipe is a reasonable item after that.

**Why is mAP@50 only around 0.42?**
* RDD2022 is a hard real-world benchmark: thin cracks, varying cameras and lighting, distant
  defects, and inconsistent labelling of small or faint damage.
* Our model is deliberately small (nano), trained on 3,301 images on a laptop.
* Published RDD results with larger models, higher resolution, much more data and ensembles are
  clearly higher. We don't claim to be competitive with them. Our goal was a measured, honest
  lightweight system.

**What does mAP mean?**
* For one class, rank all predictions by confidence. A prediction is a true positive if it overlaps
  an unmatched ground-truth box of the same class with **IoU ≥ 0.5** (intersection over union of the boxes).
* Sweeping the confidence threshold gives a **precision–recall curve**. **AP** is the area under it,
  a threshold-independent summary.
* **mAP@50** = mean AP over the 4 classes at IoU 0.5.
* **mAP@50:95** = mAP averaged over IoU thresholds 0.50, 0.55, …, 0.95 (COCO style), so it also
  rewards tight boxes. Ours is 0.160 (baseline 0.133): our boxes are roughly right but not tightly
  aligned, which is common for long, thin cracks.

**What is precision?**
Precision = TP / (TP + FP): of everything the model reported, how much was real damage. At our
deployed threshold (0.25) it is **0.56**: 310 correct out of 552 reported. The baseline also had
0.56 (213 of 381).

**What is recall?**
Recall = TP / (TP + FN): of all real damage, how much the model found. At 0.25 it is **0.39**: 310 of
795 ground-truth boxes (baseline 0.27). Ultralytics' headline P 0.50 / R 0.41 is at the confidence
that maximises F1, not at 0.25.

**Why is recall still only 0.39?**
* Many missed defects are **small, distant or faint**, covering only a few pixels even at 640 px
  (`figures/example_fn_Czech_000031.jpg`).
* The training set is still small (3,301 images) for a nano model, and comes from two countries.
* The labels are inconsistent for faint or distant damage, so some "misses" are borderline cases.
* The 0.25 threshold: lowering it finds more damage but adds false alarms (`figures/final_F1_curve.png`).

**Is the confidence distribution a problem? Why not raise the threshold?**
* Precision rises with confidence: 0.41 for 25–39%, 0.57 for 40–49%, 0.75 for 50–69% and 0.95 for
  70–79%. So the score is informative.
* 47% of accepted detections score 0.25–0.39 (baseline 57%).
* Raising the threshold would trade recall for precision and *hide* the recall problem rather than
  fix it. For the baseline, moving from 0.25 to 0.40 dropped F1 from 0.36 to 0.23.
* Instead, we keep 0.25 and flag detections below 0.40 "verify manually".

**Why 0.25? Did you tune the threshold?**
0.25 is the Ultralytics default and was not tuned. After the audit we tuned it **on the validation
set only**, then looked at test:
- 0.16 (val F1-optimal): test F1 0.475 vs 0.460, recall 0.49 vs 0.39, but 448 false alarms vs 242.
- Per-class thresholds: test F1 0.477.

The F1 gain is small and the false-alarm cost is large, so whether to change it is a cost decision
(how expensive is a missed defect vs a wasted inspection?), not a statistical one. We have not
changed the app.

**Is the confidence score a probability?**
Not exactly: it is **under-confident**. Detections scored ~0.5 are correct about 75% of the time.
Test ECE is 0.12; Platt scaling fitted on validation brings it to 0.05
(`figures/threshold_calibration.png`). That is why the UI calls it a confidence score, not a
probability.

**Is the test set independent?**
It is a held-out split *within* RDD2022 Czech + India, made by groups of 25 consecutive frames, and
the frame groups never leak into training (this is now an automated test). It is **not** a
different country or camera, so it does not measure geographic generalisation. A
leave-one-country-out run is the proposed next methodological experiment.

**Why are transverse cracks difficult, and what did you do about it?**
* **Fewest examples:** 329 training boxes in the final set (baseline 324), vs 1,759 longitudinal
  and 2,345 potholes. The downloaded Czech/India data simply has no more.
* **Thin and horizontal:** a transverse crack is long in x but only a few pixels tall, and in a
  forward-facing view it is foreshortened by perspective.
* **Look-alikes:** pavement joints, patch edges, shadows and road markings across the lane.
* **What we did:** repeat-factor sampling showed them ~2.6× per epoch, and 640 px keeps thin
  cracks visible. The result: transverse cracks found at 0.25 went from **2 → 25 of 73**, and
  mAP@50 from 0.177 → **0.279** (bootstrap 95% CI for the recall gain: [+0.21, +0.42]). It is
  still the weakest class.
* **The problem was confidence, not confusion:** even at confidence 0.001, 18% of transverse
  cracks are never matched by any box (baseline 25%), and 7% are called longitudinal (unchanged).
* **The real fix** is more labelled transverse cracks, e.g. other RDD2022 countries such as Japan.

**Is the confusion matrix consistent with recall 0.39?**
Yes. Ultralytics builds its confusion matrix at the validation confidence of 0.001 (the setting
used for mAP), so it shows class confusions when almost every candidate is kept. The final model's
diagonal at 0.001 is 0.83 / 0.71 / 0.87 / 0.83 (longitudinal / transverse / alligator / pothole).
Recall 0.39 is at the deployed 0.25 threshold. Different thresholds, different numbers.

---

## Explainability

**How does Grad-CAM work?**
For a classifier: take the score of the class you want to explain, backpropagate it to a late
convolutional layer, average the gradients per channel to get one importance weight per feature
map, take the weighted sum of the feature maps, apply ReLU and upsample. Warm regions are where
features increased that score.

**How is Grad-CAM adapted for object detection?**
1. Run YOLO and keep the final post-NMS detections.
2. For each detection, find the raw candidate prediction (anchor point) that produced it:
   argmax of IoU × class probability. We reproduce Ultralytics' exact letterbox padding, so the
   match is exact (IoU 1.0, identical score).
3. Use that candidate's **class logit** as the target (bypassing the non-differentiable NMS).
4. Backpropagate to the three neck feature maps feeding the detection head (P3/P4/P5, strides 8/16/32).
5. Use the **HiResCAM** rule, ReLU(Σ gradient × activation) element-wise, instead of
   channel-averaged weights. This keeps the map specific to one object when several are present.
6. Normalise each level, average, upsample, crop the padding. The result is one heatmap per detection.

This follows the idea of ODAM (Zhao et al., 2023): explain each detection individually.

**What exactly is your CAM, Grad-CAM or HiResCAM?**
Mathematically it is **HiResCAM**: the gradient times the activation, element-wise, summed over
channels, followed by ReLU. Standard Grad-CAM first averages the gradient into one weight per
channel. It is applied per detection, to the anchor that produced the box, on P3/P4/P5. We call it
"Grad-CAM" in the app as the family name.

**How do you know the heatmap is meaningful?**
We tested it quantitatively instead of trusting how it looks: the deletion test (next question).
Also, 88% of each map's mass falls inside its own detection box (final model; baseline 92%), and in
images with several detections each map sits on its own object.

**What was the deletion test, and what did it show?**
Procedure (corrected v2, 40 test images, 66 detections of the final model):
1. Grey out exactly 1, 3, 5, 10 or 20% of the image, ranked by a heatmap.
2. Re-run the model and measure the drop of the detection's raw score.
3. Compare four maps: Grad-CAM, EigenCAM, a global random map, and a **box-matched random** map that
   deletes the same number of pixels inside and outside the box.

Results at 1% deleted:
- Grad-CAM: score −95%; the detection disappears at 0.25 in 97% of cases.
- Global random: −4%, disappears in 11%. EigenCAM: −13%.
- Box-matched random: **−78%**, disappears in 87%. Grad-CAM is better by **+0.17 [+0.10, +0.25]**
  (p < 1e-10). From 5% upwards, both remove nearly everything.

**Interpretation:** the heatmap reliably finds the region the model uses. Within the box it is only
modestly better than random, so I don't claim pixel-level precision. The baseline shows the same
pattern.

**Didn't you earlier claim "100% removal, 0.42 vs 0.12"?**
Yes, and it was wrong. The first version picked "the top 10%" by thresholding at the 90th
percentile of the map. Our maps are ~95% exact zeros, so the threshold was 0 and the **whole image**
was greyed out. We found this while checking an external audit, fixed it (exact-k% ranking, plus a
regression test) and withdrew the numbers. The old files are kept but marked invalid.

**Why was EigenCAM rejected?**
EigenCAM takes the first principal component of a layer's activations. It is gradient-free and
**class-agnostic**: it shows the most dominant image structure, not the evidence for a particular
detection. In the corrected test it was close to random (1% deletion: −13% vs −4% for random;
10%: −38% vs −27%), and far below Grad-CAM. Only 2–4% of its mass was inside the box. It highlighted sky,
trees and vehicles. It stays in the code only as a baseline.

---

## Severity and recommendations

**How is severity calculated?**
* Potholes and alligator cracks: **area_ratio** = box area / road-region area.
  Longitudinal and transverse cracks: **length_ratio** = max(box width / image width, box height / road-region height).
* Road region = lower 60% of the frame (dash-cam assumption).
* Thresholds = **median and 85th percentile** of that metric over all ground-truth boxes of the
  class. Example, pothole: Low < 0.013 ≤ Medium < 0.063 ≤ High. So High means "among the largest
  ~15% of potholes in the dataset".
* If a defect has ≥ 2 other defects within 25% of the image diagonal, severity rises by one level (clustering).
* Confidence never changes severity. Below 0.40 the detection is flagged "verify manually".
* The UI shows the metric value and thresholds for every detection.

**Why is severity not a real engineering measurement?**
* A single photo has **no depth**, but pothole severity in engineering standards depends heavily on depth.
* **Perspective:** the same crack looks bigger near the camera. There is no camera calibration, so
  no metric size in cm or m².
* The road region is a fixed approximation, not a segmentation.
* Thresholds are **relative to this dataset**, not to a standard such as PCI, and are **not
  validated** against field measurements or expert ratings.
It is a transparent, consistent *ranking* aid, and it is labelled as such. The UI calls its basis "apparent size", and the
disclaimer says it is not a measured extent.

**The thresholds came from the baseline training set. Are they still right for the final model?**
We checked (`outputs/evaluation/audit/severity_provenance.json`). On the final model's training set
the p50/p85 values are almost identical for potholes (0.014 / 0.062 vs 0.013 / 0.063) and alligator
cracks (0.147 / 0.330 vs 0.14 / 0.32). Only the linear-crack p85 would move, from 0.36 to 0.39. We
kept them frozen on purpose, so that baseline and final reports use the same scale.

**How are maintenance recommendations generated?**
A lookup table in `ml/configs/recommendations.yaml`: (damage group, severity) → (action, priority).
Longitudinal and transverse cracks share the "linear crack" rules. Example: pothole + High →
"Urgent patching and inspection of the surrounding pavement and base layer" (urgent). Every output
is labelled "Suggested maintenance action" with a disclaimer. A report's overall priority is its
most urgent detection.

**Why rule-based rather than AI-generated?**
* We have **no ground-truth maintenance decisions** to train or evaluate an AI recommender against.
* Rules are **transparent, deterministic and auditable**: an engineer can read and change them in a
  YAML file without retraining.
* A generative model could produce fluent but unfounded advice, which is risky for infrastructure safety.
* Rules keep the AI's role clear: detection and explanation are learned; the decision logic is
  explicit and owned by domain experts.

---

## Mapping and system

**How does GPS / mapping work?**
* Latitude/longitude are optional fields on the Analyze page, validated (both or neither, valid
  ranges). **Use Current Location** uses the browser's Geolocation API (with the user's permission).
* They are stored with the report in SQLite.
* The Map page requests reports that have coordinates and draws one Leaflet circle marker per
  report on OpenStreetMap tiles. The colour is the worst severity in the image, and the popup links
  to the full report.

**Are the demo coordinates real?**
**No.** RDD2022 images contain no GPS. The demo reports use **illustrative coordinates** in the
right country (Czech images near Prague/Brno, Indian images near Delhi), and the documentation says
so. Browser geolocation gives the position of the *device*, which may differ from where a photo
was taken. Reading EXIF GPS is future work.

**What happens if the model file is missing?**
The server still starts. `/health` reports `model_loaded: false`, the UI shows a banner, and
`/api/detect` returns HTTP 503. There are no fake predictions anywhere in the production path, and a test checks this.

**How did you test the system?**
44 automated tests (severity rules, recommendation rules, API validation, database creation and
cascade delete, report retrieval, a real-model upload → retrieve → delete cycle, and a guard that
the backend serves the configured model, `models/yolo11n_rdd_full640.pt`), a frontend production
build, and a manual browser checklist (`docs/TESTING.md`). After promoting the final model we
re-ran:
- all tests, the build and the full evaluation
- the XAI deletion test
- an end-to-end browser check: upload → result → heatmaps → history → map → report page, with no
  console or server errors.

---

## Limitations and future work

**What are the main limitations?**
1. Moderate recall (0.39 at conf 0.25); transverse cracks are still the weakest class (mAP@50 0.28).
2. The improvement can't be attributed to a single change (no ablation), and with one run per
   recipe, seed variance is unmeasured.
3. Only Czech and Indian data.
4. Severity is a relative, image-based scale: no depth, no perspective correction, not validated.
5. Boxes describe thin cracks poorly; nested duplicate boxes occur.
6. Heatmaps are coarse and show model evidence, not causation.
7. Demo coordinates are illustrative; single-user SQLite prototype without authentication.

**What would you improve with more time or GPU resources?**
1. An ablation of the four full640 changes, plus several seeds per recipe, to attribute the gain
   and put error bars on every comparison.
2. More RDD2022 countries (e.g. Japan, rich in transverse cracks) on a CUDA GPU; choose the
   confidence threshold from the F1 curve.
3. Instance segmentation for real crack length and area, plus road segmentation.
4. Perspective correction (camera calibration) and monocular depth for potholes.
5. Validate severity and recommendations with pavement engineers and survey data.
6. Stricter XAI evaluation (in-box random control, insertion curves, D-RISE).
7. EXIF GPS, video processing, PostGIS, authentication, report export.
