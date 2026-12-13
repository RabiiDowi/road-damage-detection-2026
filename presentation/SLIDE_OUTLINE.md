# Slide-by-slide presentation outline

Target: **about 12 minutes of talk plus a 3-minute live demo** (16 slides). Skip the optional
backup slides if time is short. All figures are in `presentation/figures/` and
`presentation/screenshots/`. Every number below comes from the project's result files.

The **final, deployed model** is YOLO11n trained with the "full640" recipe. The **baseline**
YOLO11n is the first complete model, kept as the comparison point. Baseline-era figures are in
`figures/baseline/` and `screenshots/baseline/`.

---

### Slide 1: Title (0:20)
**Bullets**
* Explainable AI-Based Road Damage Detection, Severity Assessment, Maintenance Recommendation and Geospatial Mapping
* Your name · programme · date

**Show:** `figures/panel_India_005612.jpg` (original | detection | explanation) as the hero image.

**Say:** "Our project detects road damage in ordinary dash-cam photos, explains every detection with a heatmap, estimates severity, suggests a maintenance action and puts the result on a map."

---

### Slide 2: Problem and research questions (0:45)
**Bullets**
* Road surveys are manual: slow, expensive, infrequent
* Dash-cam images are cheap, but too many to review by hand
* An automated aid must be accurate enough, fast, and interpretable
* **RQ1:** How effectively can a *lightweight* model detect road damage while staying fast and interpretable?
* **RQ2:** What is the trade-off between accuracy and inference speed?

**Show:** `figures/dataset_ground_truth_example.jpg`.

**Say:** "Inspectors can't watch thousands of hours of video. We wanted to know if a small model that runs on a laptop is good enough to pre-screen images, and if it can show *why* it flagged something, because an engineer won't trust a black box."

---

### Slide 3: System overview (0:35)
**Bullets**
* Road image → YOLO11n detection → severity rules → per-detection Grad-CAM → suggested action → geotagged report → map
* AI core: Python, PyTorch, Ultralytics YOLO11, OpenCV
* Web app: FastAPI + SQLite backend, React + Leaflet/OpenStreetMap frontend

**Show:** the Mermaid architecture diagram from `docs/ARCHITECTURE.md`, rendered or redrawn as a box diagram.

**Say:** "The AI core was built and evaluated first, then wrapped in a web application. The web app imports the same Python package we evaluated, so the demo runs exactly the evaluated code."

---

### Slide 4: Dataset and a fair test set (0:50)
**Bullets**
* RDD2022 (CC BY 4.0), Czech + India: 10,535 labelled images; 4 classes (D00 longitudinal, D10 transverse, D20 alligator, D40 pothole)
* **Split by groups of 25 consecutive frames** → no near-duplicate leakage
* **One fixed test set** (452 images, 795 boxes) and val set (450) for *every* model
* Training: baseline 2,098 images → final 3,301 (frames near val/test excluded)
* Transverse cracks are rare: only 329 training boxes exist in the downloaded data

**Show:** `figures/dataset_ground_truth_example.jpg` and the train-set table from `FINAL_PROJECT_SUMMARY.md` §4.

**Say:** "The images are consecutive dash-cam frames, so a random split would put near-identical frames in training and test. We split by blocks of 25 frames, and the test set never changed between models, so every comparison is like-for-like."

---

### Slide 5: Baseline model and the YOLO11n vs YOLO11s question (1:00)
**Bullets**
* YOLO11n (2.6 M params), COCO-pretrained, new 4-class head, full fine-tuning
* Baseline recipe: 2,098 images, 512 px, 25 epochs, Apple M1 GPU, ≈ 57 min
* Baseline: **mAP@50 0.343**, recall 0.27 at conf 0.25
* YOLO11s, same recipe: 3.5× larger, ~2× slower, mAP@50 **0.327** → **no gain**
* → The limit is data and training, not model size

**Show:** `figures/model_comparison.png`, the two left-hand models.

**Say:** "Our first complete model reached 0.34 mAP. The obvious idea is a bigger network, so we trained YOLO11s with the identical recipe. It was twice as slow and gave no accuracy gain. That told us the bottleneck was data and training, not capacity."

---

### Slide 6: Improvement experiment (1:00)
**Bullets**
* Same network (YOLO11n); four changes **together**:
  * more data: 3,301 training images (+63% boxes)
  * **repeat-factor sampling** (LVIS): transverse-crack images shown 2.6× per epoch
  * **640 px** instead of 512 (≈ native resolution)
  * **60 epochs** with early stopping instead of 25
* Identical: test/val images, classes, optimizer, augmentation, seed, evaluation, threshold 0.25
* Smoke test first (memory 2.3 GB), then ≈ 4.8 h on the M1

**Show:** `figures/final_training_curves.png`.

**Say:** "We designed one experiment aimed at recall and the transverse class. We found that the baseline had already used almost every transverse crack in the data, so we couldn't just add more; we oversampled them instead. Everything else that could affect the comparison stayed identical."

---

### Slide 7: Final results vs baseline (1:15)
**Bullets**
* **mAP@50 0.343 → 0.417**; mAP@50:95 0.133 → 0.160
* At conf 0.25: **recall 0.27 → 0.39**, precision 0.56 → 0.56, F1 0.36 → 0.46
* **Transverse cracks found: 2 → 25 of 73**
* Paired bootstrap (25-frame groups, exact headline matching): ΔmAP@50 **+0.074, 95% CI [+0.043, +0.110]**; both countries improve
* Cost: 1.4× latency (16 ms GPU, 55 ms CPU), same 5.5 MB size

**Show:** `figures/final_results_table.png`.

**Say:** "The final model finds about a hundred more defects on the same test set, at the same precision, and transverse cracks went from practically never detected to a third. The bootstrap interval excludes zero, so this is not test-set luck. But I want to be precise: four things changed at once, so we can't say *which* one caused the gain. That would need an ablation."

---

### Slide 8: What the confidence scores tell us (0:40)
**Bullets**
* Precision rises with confidence: 0.41 (25–39%) → 0.57 (40–49%) → 0.75 (50–69%) → 0.95 (70–79%)
* 47% of accepted detections are 25–39% (baseline: 57%)
* → The app flags detections below 0.40 "verify manually"
* Raising the threshold would trade recall for precision, so we keep 0.25

**Show:** `figures/confidence_ranges.png`.

**Say:** "The confidence score is meaningful: high-confidence detections are almost always right. Low-confidence ones are a coin flip, so instead of hiding them we keep them and flag them for a human."

---

### Slide 9: Why plain Grad-CAM doesn't fit detectors (0:40)
**Bullets**
* Grad-CAM explains one class score of a classifier
* A detector has thousands of candidate boxes; final boxes come from non-differentiable NMS
* Averaged gradients mix evidence from all objects in the image
* → We need an explanation **per detection**

**Show:** a simple diagram: image → YOLO → many candidates → NMS → final boxes, with a "?" at NMS.

**Say:** "If you apply classification Grad-CAM to a detector, you don't know *which* detection you're explaining. We need one heatmap per box."

---

### Slide 10: Detection-targeted Grad-CAM (0:50)
**Bullets**
* For each final box, find the raw candidate that produced it (IoU × score; exact match)
* Target = that candidate's class logit
* Backpropagate to the 3 neck feature maps (P3/P4/P5)
* Map = ReLU(Σ gradient × activation) per level (HiResCAM rule), averaged, upsampled
* One heatmap per detection

**Show:** `figures/gradcam_India_005612_det1.jpg` (alligator crack) and `figures/gradcam_India_005612_det2.jpg` (pothole) side by side.

**Say:** "Same image, two detections, two different heatmaps. The pothole's map sits on the pothole, and the alligator crack's map covers the cracked area. That is the point of a per-detection method."

---

### Slide 11: Are the heatmaps faithful? Deletion test (1:00)
**Bullets**
* Grey out exactly 1–20% of the image ranked by each heatmap; measure the raw detection score
* Final model (40 images, 66 detections), deleting 1%: Grad-CAM **−95%** score; global random −4%; EigenCAM −13%
* Strict control, random pixels with the same count **inside the box**: −78%. Grad-CAM is better by +0.17 [0.10, 0.25], but the gap vanishes by 5–10%
* → The heatmaps reliably locate the detected region; within the box they are only weakly specific
* An earlier "100% removal" result was a bug (the whole image was greyed); found during the audit and corrected

**Show:** `figures/xai_deletion_test.png`.

**Say:** "A heatmap can look convincing and still be meaningless, so we tested it, and an independent review made us test it harder. Deleting just one percent of the image where Grad-CAM points almost always kills the detection; random pixels almost never do. EigenCAM is near random, which justifies the detection-specific method. But the strict control matters: random pixels inside the same box are nearly as damaging. So the honest claim is that the heatmap finds the right region, not the exact pixels. I also want to mention that our first version of this test had a bug that greyed out the whole image; we found it, fixed it and withdrew those numbers."

---

### Slide 12: Severity and maintenance suggestions (0:50)
**Bullets**
* Potholes and alligator cracks: area share of the road region; linear cracks: extent share
* Thresholds = **median and 85th percentile** of ground-truth sizes → "High" = largest ~15%
* Clusters of ≥ 3 nearby defects raise severity by one level
* Confidence < 0.40 → "verify manually" flag (never changes severity)
* Type × severity → suggested action + priority (YAML rule table), labelled as a suggestion

**Show:** `figures/severity_metric_distribution.png` or the threshold table (`FINAL_PROJECT_SUMMARY.md` §10).

**Say:** "We deliberately kept this rule-based and transparent. The thresholds come from the data, and each report shows the exact numbers behind its severity. It is a relative scale: one photo can't measure depth, and perspective makes near defects look larger."

---

### Slide 13: Web application (0:35)
**Bullets**
* FastAPI: `/api/detect`, reports CRUD, statistics, health; input validation; no fake predictions
* SQLite: reports 1 → N detections (cascade delete)
* React: Dashboard, Analyze, Report, History, Map; Leaflet + OpenStreetMap markers by severity

**Show:** `screenshots/02_report_13.png` (top half) and `screenshots/04_map.png`.

**Say:** "Everything the model produces is stored per detection, so a maintenance team can browse history or look at the map by severity. If the model file is missing, the system says so instead of inventing results."

---

### Slide 14: Live demo (3:00)
Follow `presentation/DEMO_SCRIPT.md`. If anything fails, switch to the screenshots in `presentation/screenshots/`.

---

### Slide 15: Limitations (0:45)
**Bullets**
* Recall 0.39: most defects are still missed; transverse cracks remain the weakest class (mAP@50 0.28)
* The gain is a **package effect**: no ablation, one run per recipe (seed variance unmeasured)
* Only Czech and Indian images; only 329 transverse training boxes exist in them
* Severity: no depth, no perspective correction, not validated by engineers
* Heatmaps are coarse; demo coordinates are illustrative (RDD has no GPS)

**Show:** `figures/example_fn_Czech_000031.jpg` (missed defects, in yellow).

**Say:** "These are the honest limits. The most important one scientifically: we know the package of changes works, but not which part of it."

---

### Slide 16: Conclusion and future work (0:45)
**Bullets**
* RQ1: a 2.6 M-parameter model reaches **0.42 mAP@50**, runs in real time (16 ms GPU), and its explanations reliably locate the detected region → a useful **screening aid**
* RQ2: a bigger network doubled latency for no gain; better data and training on the *same* small network gave +0.07 mAP@50 for 1.4× latency
* Next: ablation + seeds, more countries for rare classes, segmentation, perspective correction, expert validation

**Show:** `figures/panel_India_005612.jpg` again.

**Say:** "To conclude: a small, fast, explainable detector is practical today as a first filter for road inspections. In our setting, accuracy came from better data and training, not from a bigger model, and we measured both the gains and the limits honestly. Thank you, I'm happy to take questions."

---

## Optional backup slides (use only for questions)
* **B1 Per-class results and curves:** `figures/final_results_table.png` (per-class rows), `figures/final_F1_curve.png`, `figures/final_PR_curve.png`
* **B2 Error examples (final model):** `figures/example_tp_*.jpg`, `figures/example_fp_*.jpg`, `figures/example_fn_*.jpg`
* **B3 Transverse crack detected:** `figures/panel_Czech_002041.jpg` (two longitudinal cracks + one transverse crack, all correct)
* **B4 Known limitation:** `figures/panel_India_006444.jpg` (two alligator-crack boxes, one nested in the other)
* **B5 Confusion matrix:** `figures/final_confusion_matrix_normalized.png`. It is built at confidence **0.001**, the mAP setting, so it shows *which classes get confused*, not the recall at 0.25. Don't compare its diagonal with the 0.39 recall.
* **B6 Baseline figures:** `figures/baseline/` (the original YOLO11n panels and curves; `xai_deletion_test_v1_INVALID.png` is the withdrawn v1 test)
* **B7 Database schema:** the ER diagram in `docs/ARCHITECTURE.md`
* **B8 Threshold and calibration:** `figures/threshold_calibration.png`. On validation, 0.16 maximises F1 (test 0.475 vs 0.460 at 0.25, with 85% more false alarms). The scores are under-confident (ECE 0.12 → 0.05 with Platt scaling). Not deployed: it is a cost decision.
* **B9 Independent audit:** `docs/AUDIT_RESPONSE.md`. Which findings were correct, which were not, and what was fixed.
