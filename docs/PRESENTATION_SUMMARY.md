# AI methodology: presentation summary

> Short version, updated 10 Dec 2026 after the final model was promoted. The complete presentation
> pack (summary, slide outline, Q&A, demo script, backup checklist, figures) is in
> [`presentation/`](../presentation/README.md), which supersedes this file.

**Problem.** Road agencies inspect roads manually, which is slow and expensive. Can a lightweight
vision model find road damage in ordinary dash-cam photos fast enough for routine monitoring, and
explain *why* it flagged something?

**Pipeline.** Road image → YOLO11 detection → rule-based severity → per-detection Grad-CAM
explanation → suggested maintenance action → geotagged report on a map.

## 1. Data
* **RDD2022** (multi-national road damage dataset, CC BY 4.0). Czech + India subsets (10,535 labelled images).
* Four classes: longitudinal crack (D00), transverse crack (D10), alligator crack (D20), pothole (D40).
* **Fixed held-out test set** of 452 images (795 boxes) and a val set of 450 images. Both are split
  by groups of consecutive frames, so near-duplicate frames cannot leak into evaluation. Every model
  is evaluated on exactly these images.
* **Baseline training set:** 2,098 images.
* **Final training set:** 3,301 images. It adds every remaining labelled image with damage, and
  excludes all frames that share a frame group with val/test images.

## 2. Models: transfer learning, three trained models
* All models are COCO-pretrained YOLO11; the backbone and neck are reused, and a new 4-class head
  is trained.
* **Baseline YOLO11n** (2.6 M parameters): 2,098 images, 512 px, 25 epochs.
* **YOLO11s** (9.4 M): same recipe. It is 3.5× bigger and 2× slower, with **no accuracy gain**
  (0.327 vs 0.343 mAP@50). So the baseline was limited by data and training, not by model size.
* **Final YOLO11n (deployed), "full640" recipe:**
  - same network, 3,301 images
  - **repeat-factor sampling**: rare transverse-crack images are shown ~2.6× per epoch
  - **640 px** input, close to the native resolution
  - **60 epochs** with early stopping

## 3. Evaluation (test split, conf 0.25)

| | Baseline YOLO11n | YOLO11s | **Final YOLO11n** |
|---|---|---|---|
| mAP@50 / mAP@50:95 | 0.343 / 0.133 | 0.327 / 0.120 | **0.417 / 0.160** |
| Precision / recall / F1 at 0.25 | 0.56 / 0.27 / 0.36 | 0.59 / 0.25 / 0.35 | **0.56 / 0.39 / 0.46** |
| Transverse cracks found | 2 / 73 | 3 / 73 | **25 / 73** |
| Latency GPU / CPU | 11.5 / 41 ms | 22.3 / 80 ms | 16.0 / 55 ms |
| Size | 5.5 MB | 19.2 MB | 5.5 MB |

* **Beyond noise?** A paired bootstrap using the headline metric's own matches, resampling
  25-frame groups, gives ΔmAP@50 = **+0.074**, 95% CI [+0.043, +0.110], and Δrecall = +0.12
  [+0.09, +0.15]. Precision is unchanged (+0.00 [−0.04, +0.05]), so the gain is in finding more
  damage. Both countries improve separately.
* **Honest scope:**
  - Four changes were made at once (data, sampling, resolution, epochs), so the gain cannot be
    attributed to any single one.
  - There was one run per recipe, so training-seed variance is not measured.
* **Remaining weakness:** recall 0.39, so most damage is still missed. 47% of accepted
  detections score 0.25–0.39, where precision is only 0.41; the app flags these for verification.

## 4. Explainability (the key contribution)
* Plain Grad-CAM does not fit detectors: there are thousands of candidate outputs, NMS is not
  differentiable, and averaged gradients mix all objects.
* **Our method:** for every final detection, find the raw YOLO prediction that produced it, and
  backpropagate *its* class logit to the three neck feature maps (P3/P4/P5). We use the HiResCAM rule
  (gradient × activation, element-wise), so each map is specific to *one* detection.
* **Tested quantitatively (corrected deletion test v2, final model, 40 images / 66 detections):**
  - Greying out just 1% of the image where Grad-CAM points drops the raw detection score by
    **95%**. For a global random map the drop is 4%, and for EigenCAM 13%.
  - **Stricter control:** a random map that deletes the same number of pixels *inside the box* drops
    it by 78%. Grad-CAM is significantly better (+0.17 [+0.10, +0.25]), but the gap is small, and
    vanishes beyond 5%.
  - **Honest reading:** the heatmaps reliably point at the detected region. Evidence that they find
    the specific pixels *within* the box is weak.
  - 88% of the heatmap mass lies inside the box. The baseline shows the same pattern.
  - An earlier "100% removal" result came from a bug that greyed out the whole image; it is
    withdrawn.
* Honest framing: the heatmap shows where the model's evidence is concentrated. It is not proof of
  causal reasoning.

## 5. Severity and recommendations (transparent prototype rules)
* A size metric per damage type: area share of the road region for potholes and alligator cracks,
  and extent share for linear cracks.
* **Thresholds are calibrated from data** (median and 85th percentile of ground-truth defect
  sizes), not hand-picked.
* Clusters of nearby defects raise the level by one step. Low confidence (< 0.40) is *flagged*
  for verification but never changes severity.
* The maintenance suggestion comes from a type × severity lookup table (YAML), always labelled
  "Suggested maintenance action".
* Not validated against field data. Single images cannot measure depth, and perspective distorts
  size.

## 6. System
FastAPI + SQLite (reports 1–N detections) + React/Leaflet/OpenStreetMap:
- Every result is stored with its original, annotated and heatmap images and optional GPS.
- Reports are shown on a severity-coloured map and in a history view.
- If the model is missing, the system says so; it never fakes predictions.

## 7. Answers to the research questions
1. **Effectiveness:** a 2.6 M-parameter model reaches **0.42 mAP@50** on a hard real-world
   two-country dataset, trained on a laptop. It runs in real time (16 ms GPU / 55 ms CPU) and its
   explanations are measurably faithful. With recall 0.39, it is a *screening* aid with human
   verification, not an autonomous inspector.
2. **Trade-off:** a bigger network (YOLO11s) doubled latency for no gain. More data, longer
   training and near-native resolution on the *same* small network gave +0.07 mAP@50 for 1.4×
   latency. In a data-limited setting, accuracy is bought more cheaply with data and training than
   with model size.

## 8. Limitations and future work
**Limitations:**
- recall is still moderate (0.39) and transverse cracks remain the weakest class (mAP@50 0.28)
- the improvement is not attributed to individual factors (no ablation, single seed)
- two countries only
- no depth or perspective correction for severity
- rules not validated by engineers

**Next:**
- an ablation (e.g. the same run without oversampling) and several seeds
- more countries (Japan has many transverse cracks), on a CUDA GPU
- segmentation instead of boxes
- road segmentation plus perspective correction
- expert validation

## 9. Suggested talking points (≈ 5–6 minutes)

1. **Motivation (30 s).** Manual inspection is slow. Can a *lightweight* model detect damage fast
   enough and *explain* its decisions?
2. **Data and rigour (45 s).** RDD2022, 4 classes. One fixed test set of 452 images, split by frame
   groups and identical for every model.
3. **Baseline → diagnosis → improvement (1 min 30 s).**
   - The baseline reached 0.34 mAP@50 and recall 0.27.
   - YOLO11s didn't help, which shows the limit was data and training, not capacity.
   - So we enlarged the training set, oversampled transverse cracks, trained at 640 px for 60
     epochs, and got **0.42 mAP@50, recall 0.39, transverse cracks 2 → 25 of 73**.
   - ΔmAP@50 +0.074, bootstrap CI [+0.04, +0.11], which excludes zero. Be explicit that this is a package of changes.
4. **Explainability (1 min 15 s).**
   - Why plain Grad-CAM doesn't fit detectors, and our per-detection approach.
   - The corrected deletion test: 1% of Grad-CAM pixels removes 95% of the score, vs 4% for random.
     But a random deletion inside the box is nearly as strong, so the claim is "it points at the
     right region", not "it finds the exact pixels".
5. **Severity and recommendations (45 s).** Data-calibrated thresholds, transparent, labelled as
   suggestions.
6. **Live demo (1 min).** Upload `India_005612.jpg` with coordinates. Show the alligator crack
   (High, urgent) and the pothole (Low), the heatmaps, the map marker and the history.
7. **Honest limitations (30 s).** Recall 0.39, no factor attribution, two countries, no depth.

Likely questions:
- *Why is mAP only 0.42?* Hard benchmark, nano model, 3.3k images on a laptop; published results
  use far more data and compute.
- *Which change helped most?* Unknown: four changes together. The final weights run at 512 px still
  score 0.406, so most of the gain is in training, not inference resolution.
- *Is the gain real?* Yes: the paired bootstrap 95% CI is [+0.06, +0.13] mAP@50.
- *How do you know the heatmaps are right?* The deletion test against a random baseline.
