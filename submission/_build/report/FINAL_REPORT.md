# Abstract {-}

Road agencies still find most pavement defects by visual inspection, which is slow and expensive and is rarely repeated often enough. This project develops and evaluates an explainable road-damage detection system for ordinary dash-camera images. A YOLO11 detector localises four damage types (longitudinal, transverse and alligator cracks, and potholes). Each detection is given a calibrated confidence, a HiResCAM heatmap that is specific to that detection, a rule-based estimate of apparent severity and a maintenance suggestion. The system is delivered as a FastAPI and React web application.

The detector was developed through fourteen controlled cloud training runs. Recipes were compared with paired bootstrap confidence intervals over 25-frame groups and, where possible, repeated seeds. Training-data diversity was the dominant factor. Adding Japanese images improved mAP@0.5 on the Czech–Indian test set by 0.069 [0.041, 0.096] relative to a matched control, and adding United States images improved the US test by 0.150 [0.100, 0.191]. Moving from YOLO11n to YOLO11s added a smaller but reproducible 0.014 [0.003, 0.024] on validation.

The final model, YOLO11s at 640 px, was selected using validation data only. On a pooled held-out test set of 2,448 images from four countries it reaches mAP@0.5 0.605, mAP@0.5:0.95 0.299 and F1 0.607 [0.588, 0.623]. On China MotorBike, a country never used for training, calibration, thresholds or final model selection, recall falls from 0.584 to 0.233, which quantifies the domain-shift risk. Per-class Platt scaling fitted on validation reduces the expected calibration error from 0.137 to 0.013 without changing any detection. A deletion test supports the faithfulness of the explanations: removing the 1% of pixels ranked highest by HiResCAM lowers the detection score by 96.2% on average, against 80.0% for a matched random control (p ≈ 1.4 × 10⁻¹¹). Early recipe decisions were informed by test-set results; this is disclosed, and the in-domain test figures should be read as slightly optimistic.

**Keywords:** road damage detection; YOLO11; object detection; confidence calibration; explainable AI; HiResCAM; domain shift; RDD2022

**Code and data artefacts:** <https://github.com/RabiiDowi/road-damage-detection-2026>

[[TOC]]

# Introduction

## Motivation

Cracks and potholes grow quickly once water enters the pavement, so the cost of repair rises the longer a defect goes unnoticed. Most road networks are still inspected by people who drive or walk the roads and record defects by hand. Inspection is therefore infrequent, subjective and expensive. Cameras, by contrast, are cheap and already present in vehicles and phones. Deep object detectors trained on public datasets such as RDD2022 (Arya et al., 2022) can find damage in such images (Maeda et al., 2018). In practice, however, a detector's output is only useful to an engineer if three further questions can be answered. Why did the model flag this region? How much should the reported confidence be trusted? And how much does performance drop on roads that look different from the training data?

## Problem statement and research questions

This project builds an end-to-end system that detects four classes of road damage in single images and accompanies every detection with an explanation, a calibrated confidence, an apparent-severity level and a maintenance suggestion. The work is organised around three research questions:

- **RQ1.** Which training data and recipe choices improve detection, when measured with statistically sound, controlled comparisons?
- **RQ2.** How reliable are the detector's confidence scores, and can they be made to mean what they say?
- **RQ3.** How well does the detector generalise to a country whose images it has never seen?

## Contributions

The main contributions are:

1. A controlled experimental study of fourteen training runs on free cloud GPUs. The study isolates the effects of training schedule, repeat-factor sampling, additional countries, model capacity and input resolution, using paired group-bootstrap confidence intervals and repeated seeds.
2. A final YOLO11s detector selected under a pre-registered, validation-only rule and evaluated on a pooled four-country test set and on an unseen country.
3. A per-class Platt calibration, chosen by grouped cross-validation, that makes the displayed confidence an honest estimate of the probability that a detection is correct.
4. Detection-specific HiResCAM explanations whose faithfulness is tested quantitatively with a matched-control deletion test.
5. A working web application with severity rules, maintenance recommendations, a map, a history and a model page that only displays measured results whose weights fingerprint matches the deployed model.

## Report organisation

Section 2 reviews background work. Section 3 describes the data and the measures taken against leakage. Section 4 presents the methodology: the system, training, evaluation protocol, statistics, calibration, explanations, severity rules and the application. Section 5 reports the experiments and results. Section 6 discusses them, Section 7 lists the limitations, Section 8 proposes future work and Section 9 concludes.

# Background and Related Work

## Road damage detection

Maeda et al. (2018) showed that smartphone images and standard object detectors can locate several types of road damage, and released the first large annotated dataset for the task. The dataset grew through the IEEE Global Road Damage Detection challenges into RDD2022 (Arya et al., 2022), which contains about 47,000 images from six countries annotated with a common set of damage codes. Two properties of RDD2022 matter for this project. First, the countries differ strongly in camera position, road type and annotation style, which makes cross-country generalisation a real concern. Second, images are frames from driving sequences, so neighbouring images can be nearly identical; random splitting therefore leaks information between training and test sets.

## One-stage detectors and YOLO11

One-stage detectors predict boxes and classes in a single network pass (Redmon et al., 2016) and are the usual choice when inference must be fast. YOLO11 (Jocher & Qiu, 2024) is an anchor-free one-stage detector with a C3k2 backbone, an SPPF block, a C2PSA attention block and a three-scale feature pyramid that feeds a decoupled detection head. It is trained with a task-aligned assigner (Feng et al., 2021), which ties the classification score to the quality of the predicted box. This coupling matters for calibration: a correct detection with an imperfect box receives a lower score, so raw scores tend to under-state the probability that a detection is correct. The models used here were fine-tuned from COCO-pretrained weights (Lin et al., 2014).

## Confidence calibration

A model is calibrated when, among all predictions with confidence p, a fraction p is correct. Modern neural networks are often mis-calibrated (Guo et al., 2017). Calibration error is usually summarised by the expected calibration error (ECE), which bins predictions by confidence (Naeini et al., 2015), and by the Brier score (Brier, 1950). Post-hoc calibration fits a monotone map on held-out data. Common choices are Platt scaling (Platt, 1999) and isotonic regression (Zadrozny & Elkan, 2002). For object detection, calibration has to be defined relative to a matching criterion between detections and ground truth (Küppers et al., 2020); here a detection counts as correct when it has the right class and an IoU of at least 0.5 with an unmatched ground-truth box.

## Visual explanations and their evaluation

Class activation mapping (Zhou et al., 2016) and Grad-CAM (Selvaraju et al., 2017) highlight the image regions that contribute to a prediction by combining feature maps with gradients. Grad-CAM averages the gradient over each feature map before weighting it. Draelos and Carin (2020) showed that this averaging can produce maps that point to regions the model did not actually use, and proposed HiResCAM, which multiplies gradients and activations element by element and is provably faithful for architectures that end in a linear layer. EigenCAM (Muhammad & Yeasin, 2020) needs no gradients but is class-agnostic. Explanations should be evaluated rather than judged by eye. The deletion metric (Petsiuk et al., 2018) removes the pixels an explanation ranks highest and measures how quickly the model's score falls. This project uses a deletion test with matched random controls.

# Data

## RDD2022 and class mapping

Training and in-domain evaluation use the Czech Republic, India, Japan and United States subsets of RDD2022. The China MotorBike subset is reserved as an unseen-country test set. Four damage codes are kept and mapped to classes: D00 to longitudinal crack, D10 to transverse crack, D20 to alligator crack and D40 to pothole. Other codes and boxes below a minimum size are discarded. Figure {{fig:data}} shows one held-out test image from each training country with its ground-truth boxes. The scenes differ visibly in camera height, road surface and image quality.

![{{figdef:data}} Ground-truth annotations on held-out test images from the four training countries (Czech Republic, India, Japan, United States). Box colours: blue = longitudinal, purple = transverse, orange = alligator crack, red = pothole.](fig_dataset_examples.jpg){width=4.0in}

## Splitting and leakage control

Because RDD2022 images are consecutive frames, each country's images are grouped into blocks of 25 consecutive frames, and whole blocks are assigned to the training, validation and test splits (70/15/15, seed 42). Automated tests (`backend/tests/test_kaggle_pack.py`) check that no block appears in two splits and that no China MotorBike image enters a training or validation list. As a further check, an MD5 hash comparison found no byte-identical image shared between the final training set (12,793 unique images) and the validation set or any test set. The test sets are fixed files that are byte-identical across all experiments, so every model is evaluated on exactly the same images.

## Evaluation sets

Table {{tbl:sets}} lists the evaluation sets. Model selection, calibration and threshold choices use only the validation set `val_b2`, which pools the Czech–Indian, Japanese and US validation splits (2,544 images, 5,089 boxes). The pooled in-domain test set contains 1,877 longitudinal, 1,169 transverse, 1,156 alligator and 646 pothole boxes. The US contributes only 18 potholes, so pothole results mainly reflect Czech, Indian and Japanese roads.

: {{tbldef:sets}} Fixed evaluation sets. All counts refer to the four retained classes.

| Set | Role | Images | Boxes | Transverse boxes |
|:---|:---|---:|---:|---:|
| `val_b2` (CI + Japan + US validation) | selection, calibration, thresholds | 2,544 | 5,089 | — |
| `test_ci` (Czech + India) | held-out test | 452 | 795 | 73 |
| `test_japan` | held-out test | 1,271 | 2,382 | 577 |
| `test_us` | held-out test | 725 | 1,671 | 519 |
| **Pooled in-domain test** | **final evaluation** | **2,448** | **4,848** | **1,169** |
| `test_unseen_cm` (China MotorBike) | unseen-country test | 1,977 | 4,650 | 1,096 |

## Class imbalance and repeat-factor sampling

Transverse cracks were the rarest class in the original Czech–Indian training data (329 boxes), and potholes are rare in several countries. Repeat-factor sampling (RFS; Gupta et al., 2019) over-samples images that contain rare classes. Let $f_c$ be the fraction of training images that contain class $c$ and $t$ a threshold (here $t = 0.5$). Each class receives the repeat factor

$$r_c = \max\left(1, \sqrt{t / f_c}\right), \qquad (1)$$

and each image $i$ is repeated $r_i = \max_{c \in i} r_c$ times per epoch, with stochastic rounding of the fractional part. The effect of RFS was tested explicitly (Section {{sec:rfs}}).

# Methodology

## System overview

Figure {{fig:arch}} shows the processing pipeline. An image is uploaded or taken with a phone camera, optionally with GPS coordinates. The YOLO11s detector produces boxes, classes and raw scores. Each raw score is passed through a per-class calibration map, and each detection is assigned an apparent-severity level and a maintenance action. HiResCAM produces one heatmap per detection. The report, images and heatmaps are stored in SQLite and served through a REST API to the React interface.

![{{figdef:arch}} System architecture. Every request runs the full pipeline; the explanation step is the most expensive part of the request (Section {{sec:cost}}).](fig_architecture.png){width=6.3in}

## Detector and training

All models are Ultralytics YOLO11 networks (version 8.4.231) fine-tuned from COCO weights. Table {{tbl:hyper}} lists the training configuration of the final model. Training ran on the free Kaggle tier with two NVIDIA T4 GPUs, two runs in parallel; the first models were trained locally on an Apple M1. Evaluation parity between CUDA and Apple MPS was checked: mAP@0.5 differed by at most 0.003 on the shipped models and by at most 0.006 on every cloud model.

: {{tbldef:hyper}} Training configuration of the final model (`C1_us640_11s_rfs_s1`).

| Setting | Value |
|:---|:---|
| Architecture | YOLO11s, 9.43 M parameters, 21.7 GFLOPs at 640 px |
| Initialisation | COCO-pretrained weights |
| Training data | Czech + India + Japan + US training splits with RFS ($t = 0.5$) |
| Input size, batch | 640 px, 16 |
| Optimiser | SGD (`optimizer=auto`), initial learning rate 0.01, momentum 0.9, weight decay 0.0005 |
| Schedule | cosine learning rate, 3 warm-up epochs, at most 80 epochs, early stopping patience 20 |
| Augmentation | Ultralytics defaults (mosaic, HSV, scale 0.5, translation 0.1, horizontal flip); mosaic set to switch off for the last 5 of 80 epochs |
| Checkpoint | best validation fitness on `val_b2` |
| Seed | 1 (a second seed, 0, was trained for the comparison) |

## Evaluation protocol and metrics

Two kinds of measurement are reported. Ranking quality is measured with the Ultralytics validator (confidence 0.001, NMS IoU 0.6) as mAP@0.5 and mAP@0.5:0.95, the mean over classes of the area under the precision–recall curve at one or ten IoU thresholds. Operating-point quality is measured as the application actually runs: confidence threshold 0.25, NMS IoU 0.5, and greedy, confidence-ordered, class-aware matching at IoU ≥ 0.5. With true positives TP, false positives FP and false negatives FN counted over all pooled images,

$$P = \frac{TP}{TP + FP}, \qquad R = \frac{TP}{TP + FN}, \qquad F_1 = \frac{2PR}{P + R}. \qquad (2)$$

Pooled metrics are computed over all detections of the pooled test set; they are not averages over countries.

## Statistical analysis

Two sources of uncertainty are reported separately. Test-set sampling uncertainty is estimated with a paired bootstrap over 25-frame groups (Efron & Tibshirani, 1993): groups are resampled with replacement, both models are scored on the same resample, and the 2.5th and 97.5th percentiles of the difference form a 95% confidence interval. B = 2,000 resamples are used for experiment comparisons and B = 1,000 for the final-model F1 intervals. Resampling whole groups respects the correlation between neighbouring frames. Training variability is estimated from repeated seeds (three for B1, two for B2 and C1) and reported as mean ± standard deviation. A bootstrap interval does not include seed variance, so a difference is treated as robust only when it is significant and has the same sign across seeds.

## Use of test data (disclosure)

The recipe decisions in Sessions 1 and 2 were informed by test-set results: keeping RFS, and adding first Japanese and then US training data. These decisions used `test_ci`, `test_japan` and `test_us`, which were then still unseen, and China MotorBike scores were reported alongside them. From Session 3 onward, every decision (model, seed and checkpoint selection, calibration and thresholds) used `val_b2` only, under a selection rule written down before the Session 3 results were available. The earlier decisions were coarse choices about data and sampling rather than hyperparameter tuning, but they mean the in-domain test sets are not perfectly pristine. The final in-domain test figures should therefore be read as slightly optimistic. China MotorBike was never used for fitting or final selection, but it is not perfectly blind either.

## Confidence calibration

The calibration target is the probability that a detection at the deployed operating point is a true positive. For each class $c$, Platt scaling (Platt, 1999) maps a raw score $s$ to

$$\hat{p} = \sigma\big(a_c \,\operatorname{logit}(s) + b_c\big), \qquad (3)$$

where $\sigma$ is the logistic function and $a_c, b_c$ are fitted by maximum likelihood on `val_b2` detections labelled TP or FP. Three candidates were compared: a single global Platt map, per-class Platt maps and per-class isotonic regression. The choice was made by five-fold cross-validation inside `val_b2`, with folds formed from 25-frame groups, using the Brier score

$$\mathrm{BS} = \frac{1}{N}\sum_{i=1}^{N} (\hat{p}_i - y_i)^2 \qquad (4)$$

as the pre-specified criterion, where $y_i \in \{0, 1\}$ indicates a true positive. Calibration is also reported as the expected calibration error over $M = 10$ equal-width bins of detections with raw score ≥ 0.25:

$$\mathrm{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{N}\,\big|\operatorname{prec}(B_m) - \operatorname{conf}(B_m)\big|. \qquad (5)$$

Because each map is monotone within a class, calibration changes only the displayed confidence. The set of detections, and therefore precision, recall and mAP, is unchanged.

## Threshold selection

Per-class and global thresholds that maximise F1 were fitted on `val_b2` and compared with the default 0.25 by out-of-fold F1 in the same five-fold grouped cross-validation. A precision-targeted operating point (precision ≥ 0.70 on validation) was also computed as a documented trade-off.

## Detection-specific HiResCAM

A detector makes thousands of candidate predictions, so a classification explanation cannot be applied directly. For each final detection $d$ of class $c$, the head prediction (anchor) that produced it is first identified as the anchor $a^\ast$ that maximises the product of its box IoU with $d$ and its class-$c$ probability. The target scalar is that anchor's class logit $y = z_{c,a^\ast}$. For each of the three neck feature maps $A^{(l)} \in \mathbb{R}^{K \times H_l \times W_l}$ that feed the detection head (strides 8, 16 and 32), the HiResCAM map is

$$M^{(l)} = \operatorname{ReLU}\!\left(\sum_{k=1}^{K} \frac{\partial y}{\partial A^{(l)}_k} \odot A^{(l)}_k\right). \qquad (6)$$

Each level's map is normalised by its maximum, upsampled to the input size and averaged across levels; the result is mapped back from the letterboxed input to the original image. Grad-CAM would instead weight each channel by its spatially averaged gradient, $\alpha_k = \frac{1}{HW}\sum_{i,j} \partial y / \partial A_{k,ij}$, which loses the location of the evidence. The implementation is called "gradcam" in the code because it belongs to the Grad-CAM family. An earlier version of the explainer was found to be invalid during an internal audit and was re-implemented (`outputs/evaluation/XAI_V1_INVALID.md`).

**Deletion test.** For each test detection, the $k\%$ of image pixels ranked highest by the heatmap are set to grey (value 114) and the model is run again, for $k \in \{1, 3, 5, 10, 20\}$. The region score $s$ is the highest class-$c$ probability among anchors whose box has IoU ≥ 0.5 with the original box, and the outcome is the relative drop

$$\Delta = \frac{s_{\text{before}} - s_{\text{after}}}{s_{\text{before}}}. \qquad (7)$$

The key control removes the same number of pixels at random but with the same share inside the detection box as HiResCAM. Without this matching, an explanation that is simply concentrated inside the box would beat a whole-image random control trivially. EigenCAM and a whole-image random control are reported as further baselines. Differences are tested with the Wilcoxon signed-rank test (Wilcoxon, 1945) and image-level bootstrap intervals.

## Apparent severity and maintenance recommendations

Severity is estimated from the size of the box relative to the road, approximated as the lower 60% of the image (dash-camera views). For a box of width $w$ and height $h$ in an image of width $W$ and height $H$:

$$\text{area ratio} = \frac{w\,h}{W \cdot 0.6H}, \qquad \text{length ratio} = \max\!\left(\frac{w}{W}, \frac{h}{0.6H}\right). \qquad (8)$$

Potholes and alligator cracks use the area ratio; longitudinal and transverse cracks use the length ratio. The Low/Medium boundary is the 50th percentile and the Medium/High boundary the 85th percentile of the metric over ground-truth boxes of that class in the Czech–Indian training annotations (pothole 0.013 and 0.063; alligator crack 0.14 and 0.32; linear cracks 0.24 and 0.36). A detection is raised by one level when at least two other detections have their centres within a quarter of the image diagonal, because clustered damage usually indicates a weaker pavement. Confidence does not change severity; instead, detections with calibrated confidence below 0.50 are flagged for manual verification. Each class and severity pair maps to a maintenance action (Table {{tbl:reco}}). The result is an *apparent* severity on a relative, data-driven scale, not an engineering measurement, and the application says so.

: {{tbldef:reco}} Maintenance recommendations by damage type and apparent severity (`ml/configs/recommendations.yaml`).

| Damage | Low | Medium | High |
|:---|:---|:---|:---|
| Pothole | Monitor and schedule minor patching | Localised asphalt patching (cut, clean, fill and compact) | Urgent patching and inspection of surrounding pavement and base layer |
| Longitudinal / transverse crack | Crack sealing to prevent water ingress | Crack sealing plus a pavement condition inspection | Consider resurfacing; structural inspection may be required |
| Alligator crack | Seal and monitor | Partial-depth patching and drainage/base inspection | Full-depth repair or resurfacing; structural inspection |

## Application

The backend is a FastAPI service with a SQLite database that stores each report's detections, severities, recommendations, calibrated and raw confidences, GPS position and image paths. It serves the built React frontend from the same address, so the whole system starts with one command (`./start.sh`). The interface has five pages: a dashboard of statistics; an analysis page for upload or phone-camera capture; a report view with original, detection and explanation images side by side and a heatmap per detection; a Leaflet map of reports coloured by severity; and a filterable history. A model page shows the evaluation results. The backend serves those results only if the SHA-256 fingerprint recorded with them matches the loaded weights, and the calibration sidecar is applied only if its own recorded fingerprint matches. This prevents the interface from displaying numbers that belong to a different model. The backend and ML code are covered by 78 automated tests.

# Experiments and Results

## Overview of experiments

Table {{tbl:exp}} summarises the training runs. Each comparison changes one factor relative to a reference run trained under the same conditions.

: {{tbldef:exp}} Training runs and the question each one answers. CI = Czech + India; RFS = repeat-factor sampling.

| ID | Training data | Model, input, schedule | Question |
|:---|:---|:---|:---|
| Baseline (M1) | CI, 2,098 images | YOLO11n, 512 px, 25 epochs | first working model |
| Deployed full640 (M1) | CI, 3,301 images, RFS | YOLO11n, 640 px, 60 epochs | improvement package |
| A0 / A1 | CI baseline set | YOLO11n, 512 px, 25 / 60 epochs | cloud reproduction; schedule |
| A4 / A5 | CI full set, with / without RFS | YOLO11n, 640 px, 60 epochs | effect of RFS |
| A6 | CI, RFS, B1 recipe | YOLO11n, 640 px, 80 epochs, batch 16 | matched control for B1 |
| B1 (3 seeds) | CI + Japan, RFS | YOLO11n, 640 px, 80 epochs, batch 16 | adding Japanese data |
| B1u | CI + Japan, no RFS | YOLO11n, 640 px | RFS with more data |
| B2 (2 seeds) | CI + Japan + US, RFS | YOLO11n, 640 px, 80 epochs, batch 16 | adding US data |
| B3 | CI + Japan + US, RFS | YOLO11n, 768 px | input resolution |
| C1 (2 seeds) | CI + Japan + US, RFS | YOLO11s, 640 px, 80 epochs, batch 16 | model capacity |

## Reproduction and training schedule

The cloud re-runs reproduced the locally trained models closely (A0 0.364 vs 0.343 and A4 0.424 vs 0.417 mAP@0.5 on `test_ci`). The improvement from the full640 package also reproduced: A4 − A0 = +0.056 [+0.024, +0.091], against +0.074 measured locally. A longer schedule alone (A1 − A0) changed mAP@0.5 by +0.014 [−0.010, +0.039], which is not significant, although F1 improved by +0.033 [+0.004, +0.061].

## Repeat-factor sampling {#sec:rfs}

On Czech–Indian data, RFS did not change mAP@0.5 significantly (A4 − A5 = +0.009 [−0.020, +0.041]), but it doubled transverse-crack recall at the 0.25 threshold (0.16 to 0.32), at the cost of more false positives. With Japanese data in training (B1 − B1u), RFS improved the Czech–Indian test by +0.034 [+0.007, +0.057] and China MotorBike by +0.022 [+0.012, +0.032], was neutral on Japan (+0.001 [−0.012, +0.015]) and not significant on the US (−0.023 [−0.057, +0.019]). RFS was therefore kept.

## Adding countries

Adding Japanese training data was the largest single improvement. To separate the data from recipe changes made at the same time, a matched control (A6) used exactly the B1 recipe with Czech–Indian data only. B1 − A6 was +0.069 [+0.041, +0.096] mAP@0.5 on the Czech–Indian test, and much larger on countries absent from both training sets: +0.265 [+0.227, +0.353] on the US test and +0.196 [+0.183, +0.210] on China MotorBike. A6 (0.408) and A4 (0.419) were close, so the recipe differences do not explain the gain. Adding US data (B2 − B1, median seed) improved the US test by +0.150 [+0.100, +0.191] and China MotorBike by +0.037 [+0.026, +0.048], with no significant regression elsewhere (Japan +0.001; Czech–Indian +0.024 [−0.000, +0.048]).

Figure {{fig:prog}} shows how mAP@0.5 developed on each fixed test set. Bars of the same colour are always the same images, so the chart compares stages within a test set; it does not compare different test sets with each other.

![{{figdef:prog}} mAP@0.5 on each fixed test set across development stages. A0 and A4 are single runs (US and China MotorBike values from inference-only evaluation of the seed-0 model); B1, B2 and C1 are means over seeds. Models trained on Czech–Indian data alone transfer poorly to Japan, the US and China MotorBike.](fig_progression.png){width=6.3in}

## Model capacity and input resolution

With the training data fixed at four countries, YOLO11s (C1) improved validation mAP@0.5 over YOLO11n (B2) by +0.014 [+0.003, +0.024]. The two C1 seeds did not differ significantly (+0.006 [−0.004, +0.016]), and the standard deviation of in-domain test mAP@0.5 across C1 seeds was at most 0.006. Raising YOLO11n's input from 640 to 768 px (B3 − B2) gave +0.011 [+0.001, +0.019] on validation and +0.013 on the Japanese test, and was neutral on the Czech–Indian and US tests. It did not overtake YOLO11s: C1 seed 1 − B3 = +0.009 [−0.001, +0.020] on validation, a borderline result. Table {{tbl:val}} lists the validation results and Table {{tbl:testseeds}} the test results averaged over seeds.

: {{tbldef:val}} Validation results on `val_b2` (2,544 images). F1 at the 0.25 threshold.

| Model | Seeds | mAP@0.5 | mAP@0.5:0.95 | F1 |
|:---|:---:|---:|---:|---:|
| B1, YOLO11n 640 (no US data) | 3 | 0.544 / 0.539 / 0.539 | ≈ 0.25 | 0.54–0.55 |
| B2, YOLO11n 640 | 2 | 0.593 / 0.592 | 0.291 / 0.293 | 0.592 |
| B3, YOLO11n 768 | 1 | 0.604 | 0.296 | 0.600 |
| C1, YOLO11s 640 | 2 | 0.606 / 0.613 | 0.301 / 0.304 | 0.603 / 0.609 |

: {{tbldef:testseeds}} Test mAP@0.5, mean ± standard deviation over seeds.

| Model | Czech + India | Japan | US | China MotorBike |
|:---|---:|---:|---:|---:|
| B1 (3 seeds) | 0.470 ± 0.009 | 0.542 ± 0.003 | 0.447 ± 0.010 | 0.215 ± 0.015 |
| B2 (2 seeds) | 0.491 ± 0.011 | 0.549 ± 0.003 | 0.596 ± 0.013 | 0.251 ± 0.017 |
| C1 (2 seeds) | 0.495 ± 0.001 | 0.568 ± 0.005 | 0.633 ± 0.006 | 0.277 ± 0.019 |

## Model selection

The selection rule was written down before the Session 3 results: choose the highest `val_b2` mAP@0.5; if two candidates are within 0.005, break the tie by mAP@0.5:0.95, then transverse AP@0.5, then F1. No test set, including China MotorBike, enters the rule. The selected model is C1 seed 1, YOLO11s at 640 px, with validation mAP@0.5 0.613 (Figure {{fig:sel}}). The mean over both YOLO11s seeds (0.610) is also above the best YOLO11n (0.604). Picking the better of two seeds on the set that also selected the checkpoint is slightly optimistic, so test results are reported for both seeds. After the choice it was observed that seed 1 is weaker than seed 0 on China MotorBike (−0.026 [−0.038, −0.013]); by protocol this did not change the selection.

![{{figdef:sel}} Validation mAP@0.5 for every candidate trained on the expanded data (the B1 runs have no US training data). The selected model is outlined. The axis starts at 0.50 to make the differences visible.](fig_selection.png){width=5.6in}

Figure {{fig:curves}} shows the training curves of the selected run. Validation mAP rises quickly during the first 20 epochs and flattens after about epoch 40. Validation box loss starts to rise slowly while the training losses keep falling, a sign of mild over-fitting. The checkpoint with the best validation fitness came from epoch 43, and early stopping ended training at epoch 63, before the mosaic-free final epochs were reached.

![{{figdef:curves}} Training curves of the final model. Left: training and validation losses. Right: validation metrics from the Ultralytics training-time validator, whose settings differ from the final evaluation protocol.](fig_training_curves.png){width=6.3in}

## Final model on the pooled in-domain test

Table {{tbl:final}} reports the final model on the pooled test set at the deployed threshold of 0.25. Alligator and longitudinal cracks are detected most reliably. Potholes are the hardest class: they often occupy only a small part of the image, and their recall is only 0.460. Of the 4,848 ground-truth boxes, 2,833 were detected correctly; there were 1,656 false positives.

: {{tbldef:final}} Final model on the pooled in-domain test (Czech + India + Japan + US; 2,448 images) at threshold 0.25. F1 intervals are 95% group-bootstrap CIs (B = 1,000).

| Damage type | GT boxes | TP | FP | FN | Precision | Recall | F1 [95% CI] | AP@0.5 | AP@0.5:0.95 |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Longitudinal crack | 1,877 | 1,189 | 706 | 688 | 0.627 | 0.633 | 0.630 [0.603, 0.653] | 0.664 | 0.365 |
| Transverse crack | 1,169 | 623 | 418 | 546 | 0.598 | 0.533 | 0.564 [0.529, 0.595] | 0.559 | 0.256 |
| Alligator crack | 1,156 | 724 | 316 | 432 | 0.696 | 0.626 | 0.659 [0.634, 0.686] | 0.702 | 0.354 |
| Pothole | 646 | 297 | 216 | 349 | 0.579 | 0.460 | 0.513 [0.472, 0.551] | 0.495 | 0.222 |
| **Overall** | **4,848** | **2,833** | **1,656** | **2,015** | **0.631** | **0.584** | **0.607 [0.588, 0.623]** | **0.605** | **0.299** |

Broken down by country (Table {{tbl:country}}), performance is highest on the US test and lowest on the Czech–Indian test, mainly because of lower recall.

: {{tbldef:country}} Final model by test country, threshold 0.25 (same detections as Table {{tbl:final}}).

| Test set | GT boxes | Precision | Recall | F1 | AP@0.5 | AP@0.5:0.95 |
|:---|---:|---:|---:|---:|---:|---:|
| Czech + India | 795 | 0.589 | 0.464 | 0.519 | 0.490 | 0.196 |
| Japan | 2,382 | 0.635 | 0.513 | 0.567 | 0.565 | 0.269 |
| US | 1,671 | 0.641 | 0.744 | 0.688 | 0.629 | 0.352 |

Figure {{fig:det}} shows real application outputs: a held-out Japanese image, where a pothole and an alligator crack are found, and an unseen China MotorBike image, where an alligator and a transverse crack are found.

![{{figdef:det}} Real application output on held-out images. Left: original Japanese test image. Centre: its detections with calibrated confidence and apparent severity. Right: detections on an unseen China MotorBike image.](fig_detections.jpg){width=6.3in}

## Generalisation to an unseen country

The models trained on Czech–Indian data alone reached only 0.11–0.15 mAP@0.5 on Japan, against 0.36–0.42 in-domain, and 0.02–0.04 on China MotorBike. Adding a second large and diverse country is what made the detector transfer. The final model reaches 0.265 mAP@0.5 on China MotorBike, against 0.033 for the previously deployed Czech–Indian model. The drop from in-domain performance is still large (Table {{tbl:cm}}, Figure {{fig:domain}}). Precision holds up reasonably well (0.529), but recall falls to 0.233, so the model misses most damage on these roads. Potholes fail almost completely: only 27 of 235 are found, and 165 of the 192 pothole detections are false positives (precision 0.141). Alligator cracks transfer best (F1 0.547).

: {{tbldef:cm}} Final model on China MotorBike (1,977 images; never used for training, calibration, thresholds or final model selection), threshold 0.25.

| Damage type | GT boxes | Precision | Recall | F1 [95% CI] | AP@0.5 |
|:---|---:|---:|---:|---:|---:|
| Longitudinal crack | 2,678 | 0.559 | 0.196 | 0.290 [0.270, 0.309] | 0.282 |
| Transverse crack | 1,096 | 0.488 | 0.220 | 0.303 [0.271, 0.336] | 0.291 |
| Alligator crack | 641 | 0.690 | 0.452 | 0.547 [0.507, 0.582] | 0.431 |
| Pothole | 235 | 0.141 | 0.115 | 0.126 [0.085, 0.170] | 0.054 |
| **Overall** | **4,650** | **0.529** | **0.233** | **0.323 [0.307, 0.340]** | **0.265** |

![{{figdef:domain}} Per-class precision, recall and AP@0.5 on the pooled in-domain test and on the unseen China MotorBike set. Recall collapses for every class out of domain; pothole precision also collapses.](fig_per_class_domain.png){width=6.3in}

## Confidence calibration and thresholds

The raw scores of the final model are under-confident in-domain: the mean raw score of reported detections is 0.494, while 63.1% of them are correct. This is consistent with the task-aligned assigner, which lowers the score of correct detections whose boxes are imperfect. Table {{tbl:cal}} shows the cross-validated comparison of calibration methods. Per-class Platt scaling had the lowest Brier score, but its margin over global Platt scaling (0.00003) is a practical tie. Per-class Platt was kept because it also has a lower ECE than global Platt and is equally simple. Isotonic regression has the lowest ECE but a higher Brier score, and Brier was the criterion fixed before fitting.

: {{tbldef:cal}} Calibration methods compared by five-fold grouped cross-validation on `val_b2`.

| Method | Brier score | ECE |
|:---|---:|---:|
| Raw scores | 0.15987 | 0.074 |
| Global Platt | 0.15151 | 0.022 |
| **Per-class Platt (selected)** | **0.15148** | **0.020** |
| Per-class isotonic | 0.15200 | 0.009 |

On the pooled test set, calibration reduces ECE from 0.137 to 0.013 and the Brier score from 0.217 to 0.198; per class, calibrated ECE is at most 0.064 (Figure {{fig:rel}}a). On China MotorBike the overall ECE improves from 0.106 to 0.052 (Figure {{fig:rel}}b), but potholes become more over-confident (0.289 to 0.394). The calibration therefore does not transfer out of domain for that class.

![{{figdef:rel}} Reliability diagrams for raw and calibrated confidence. A perfectly calibrated model lies on the diagonal. (a) In-domain, calibration moves the curve onto the diagonal. (b) Out of domain, the overall curve improves, but the pothole class (not shown separately) becomes more over-confident.](fig_reliability.png){width=6.3in}

Threshold tuning brought no benefit. Out-of-fold F1 was 0.6088 for the default 0.25, 0.6080 for per-class thresholds and 0.6073 for a global threshold, so 0.25 is used for every class. The default was added as an explicit candidate after the cross-validation results were seen; no test data was involved. Table {{tbl:op}} confirms on the test set that tuned thresholds would not have helped, and shows the cost of a precision target.

: {{tbldef:op}} Operating points on the pooled in-domain test. Thresholds are given in the order longitudinal / transverse / alligator / pothole and were all fitted on validation.

| Operating point | Thresholds | TP | FP | FN | Precision | Recall | F1 |
|:---|:---|---:|---:|---:|---:|---:|---:|
| **Default (deployed)** | **0.25 / 0.25 / 0.25 / 0.25** | **2,833** | **1,656** | **2,015** | **0.631** | **0.584** | **0.607** |
| F1-tuned per class | 0.25 / 0.28 / 0.25 / 0.18 | 2,829 | 1,662 | 2,019 | 0.630 | 0.584 | 0.606 |
| Precision ≥ 0.70 on validation (not deployed) | 0.35 / 0.36 / 0.25 / 0.38 | 2,448 | 1,066 | 2,400 | 0.697 | 0.505 | 0.586 |

## Faithfulness of the explanations

Figure {{fig:cam}} shows heatmaps produced by the application. Each map belongs to one detection and concentrates on the defect inside its box. The deletion test was re-run on the final model with 65 detections from 40 Czech–Indian test images (Table {{tbl:del}}, Figure {{fig:del}}). Removing only 1% of the image pixels, those ranked highest by HiResCAM, lowered the detection's region score by 96.2% on average, against 80.0% for the matched random control, a difference of +16.3 percentage points [+10.8, +22.0] (p = 1.4 × 10⁻¹¹). After this deletion, 98.5% of the detections disappeared from the application's output. On average, 87% of the heatmap mass lay inside the detection's own box. The class-agnostic EigenCAM performed no better than random pixels, which confirms that it is not suitable for explaining individual detections. The figures for the previous YOLO11n model were similar (1%: 94.9% vs 77.9%), so the explainer remained faithful after the model change.

![{{figdef:cam}} Per-detection HiResCAM heatmaps from the application. Top: alligator crack and pothole on the held-out Japanese image. Bottom: alligator crack and transverse crack on the unseen China MotorBike image. Warm colours mark the features that most increased the score of that detection.](fig_hirescam.jpg){width=4.6in}

: {{tbldef:del}} Deletion test on the final model (65 detections, 40 Czech–Indian test images): mean relative drop of the region score.

| Pixels removed | HiResCAM | Random (matched) | EigenCAM | Random (whole image) | HiResCAM − matched [95% CI] | Wilcoxon p |
|:---|---:|---:|---:|---:|---:|---:|
| 1% | 96.2% | 80.0% | 4.7% | 5.2% | +16.3 pp [+10.8, +22.0] | 1.4 × 10⁻¹¹ |
| 3% | 99.96% | 93.5% | 6.3% | 10.1% | +6.4 pp [+2.1, +13.2] | 3.4 × 10⁻¹⁰ |
| 5% | 99.97% | 97.9% | 7.6% | 14.0% | +2.0 pp [+0.7, +3.6] | 2.5 × 10⁻⁸ |

![{{figdef:del}} Deletion curves. Removing the pixels ranked highest by HiResCAM destroys the detection faster than removing the same number of random pixels with the same in-box share. EigenCAM does no better than random pixels.](fig_deletion.png){width=4.4in}

The test has two caveats. Grey pixels are themselves an out-of-distribution input, and the test measures faithfulness to the model, not whether the model is right. A faithful heatmap for a false positive shows what misled the model; it does not make the detection correct.

## Severity and recommendation checks

Over the 4,489 detections on the pooled test set, every detection received a class-specific rule (no fallbacks). For correct detections, the severity computed from the predicted box equalled the severity computed from the matched ground-truth box in 88.0% of cases and was always within one level. The manual-verification flag (calibrated confidence below 0.50) marked 28.5% of detections. Their observed precision was 0.405, against 0.722 for unflagged detections, so the flag separates less reliable detections as intended.

## Computational cost {#sec:cost}

Table {{tbl:cost}} reports the measured cost on an Apple M1 laptop with 8 GB of memory. YOLO11s roughly doubles inference time relative to YOLO11n, but the full request is dominated by the explanation step, which computes one backward pass per detection. A complete request, from upload to saved report with explanations, takes about a third of a second.

: {{tbldef:cost}} Mean latency per image on an Apple M1 (8 GB), and model size.

| Measure | YOLO11s (final) | YOLO11n (previous) |
|:---|---:|---:|
| Inference, Apple GPU (MPS) | 34.6 ms | 16.5 ms |
| Inference, CPU only | 107.0 ms | 61.8 ms |
| Detection + severity + recommendation | 34.4 ms | 16.6 ms |
| … plus HiResCAM explanations | 313.5 ms | 167.0 ms |
| Full application request (upload to saved report) | 324.4 ms | 177.7 ms |
| File size / parameters / GFLOPs | 19.19 MB / 9.43 M / 21.7 | 5.51 MB / 2.61 M / 6.6 |

## The application

Figure {{fig:ui}} shows the report view and the map. The report view puts the original image, the detections and the explanation side by side and lets the user select the heatmap of each detection. For each detection it shows the calibrated confidence, the raw score, the apparent severity, the recommended action and, where relevant, the manual-verification flag. The map places reports by GPS position and colours them by worst severity.

![{{figdef:ui}} The web application. Top: report view for a held-out Japanese test image, with detections, per-detection HiResCAM and calibrated confidence. Bottom: map of stored reports coloured by severity (coordinates of the demonstration reports are illustrative).](fig_ui_combined.jpg){width=4.7in}

# Discussion

**What improved the detector (RQ1).** The controlled comparisons give a clear ranking of the factors. Data diversity mattered most. Adding Japanese data raised performance even on the original Czech–Indian test against a matched control, and it raised performance on countries absent from training by 0.196 to 0.265 mAP@0.5. Adding US data then gave the largest single gain on its own test set. Capacity (YOLO11s) and resolution (768 px) gave smaller gains of about 0.01 mAP@0.5. The YOLO11s gain is reproducible across seeds; the resolution gain is significant on validation but does not overtake YOLO11s. Repeat-factor sampling was mainly useful for the rare transverse class, and became clearly helpful only once more data was available. The schedule length alone had no significant effect. These results suggest that, for this task, effort is better spent on collecting varied data than on larger models or longer training.

**Honest confidence (RQ2).** The raw YOLO11 scores are systematically under-confident in-domain, which a user would misread as weakness: in-domain, detections with a raw score of about 0.55 are correct about 70% of the time. A monotone per-class Platt map fitted on validation removes most of this error without changing any detection. It is also simple to explain and to audit. The comparison of methods was close, and the report says so rather than claiming a clear winner. The calibration is only valid for roads similar to the training data: on China MotorBike, pothole confidence becomes more misleading after calibration. A deployment in a new region therefore needs its own calibration check.

**Generalisation (RQ3).** The unseen-country result is the most important limitation of the system. Precision stays moderate, so a detection on an unfamiliar road is still more likely right than wrong (except for potholes), but recall falls to about a quarter of the damage. The system should be presented as an aid for roads similar to those it was trained on, and a new region needs a small set of local labels before deployment.

**Explanations.** The deletion test shows that HiResCAM explanations are faithful to the model's decision for individual detections, and that a popular gradient-free alternative, EigenCAM, is not. The matched control is important. A naive comparison with whole-image random pixels would have reported a gap of more than 90 percentage points, most of it simply because the heatmap lies inside the box.

**Threats to validity.** Three threats remain. First, early recipe decisions looked at test results (Section 4.5), so the in-domain test numbers are slightly optimistic. Second, most ablations have one seed, and bootstrap intervals do not include training variance. Third, RDD2022 labels are noisy and inconsistent between countries, especially for crack extent and the box granularity of alligator cracks. This limits the attainable scores and adds noise to every comparison.

# Limitations

- **Test-set reuse.** Session 1–2 recipe decisions used test results, so the in-domain test numbers are slightly optimistic. China MotorBike was never used for fitting or selection, but its scores were visible during those decisions.
- **Few seeds.** Most ablations used one seed; B1 used three, and B2 and C1 two. Bootstrap intervals do not cover training variance.
- **Seed choice.** The deployed seed was the better of two on validation, which is slightly optimistic; on the unseen country it is the weaker seed (−0.026 mAP@0.5).
- **Domain shift.** Recall falls to 0.233 on an unseen country, and potholes fail there almost completely.
- **Calibration out of domain.** Calibration was fitted in-domain; on China MotorBike it leaves potholes over-confident.
- **Precision target.** Precision ≥ 0.70 is reached only at higher thresholds that cost recall (P 0.697, R 0.505). The deployed default threshold gives P 0.631 and R 0.584.
- **Severity.** Apparent severity is based on image-plane box size and clustering, without camera calibration or depth. Its thresholds come from Czech–Indian annotations only, so "High" means large relative to that subset.
- **Explanation coverage.** The deletion test used 40 Czech–Indian images (65 detections); Japanese and US images were not tested. Saliency maps show what drives the score, not a causal reason.
- **Pothole data.** The US test set contains only 18 potholes, so pothole results mainly reflect Czech, Indian and Japanese roads.
- **Compute.** Only free GPUs were used. Larger models, YOLO26 and small-object methods such as a P2 head or tiled inference were not explored within the deadline.

# Future Work

The results point to four concrete next steps. First, label a small set of images from each target region and fine-tune on them, because data diversity gave the largest gains in this study. Second, add a small-object head (P2) or tiled inference to improve thin cracks and distant potholes, which drive most missed detections. Third, calibrate the severity scale against measured damage, for example the depth and area of potholes recorded in the field, and re-derive the thresholds on all training countries. Fourth, extend the deletion test to every country and re-check calibration whenever the system is deployed in a new region. Ensembles, test-time augmentation and NMS-free detectors such as YOLO26 are further options, the last one requiring an adapted explainer.

# Conclusion

This project produced an explainable road-damage detection system that tells its user where the damage is, how far to trust each detection, what drove the model's decision, how severe the damage appears and what action to consider. Controlled experiments showed that varied training data improved the detector far more than model size or input resolution. The final YOLO11s model reaches mAP@0.5 0.605 and F1 0.607 on 2,448 held-out images from four countries. Calibration makes its confidence honest in-domain (ECE 0.137 to 0.013), and a matched deletion test supports the faithfulness of its per-detection HiResCAM explanations. The evaluation also states clearly where the system fails: on a country it has never seen, it finds only about a quarter of the damage, and its pothole predictions there are unreliable. With these limitations and the earlier use of test results disclosed, the system is a credible prototype for assisting inspection on roads similar to its training data.

# References {-}

Arya, D., Maeda, H., Ghosh, S. K., Toshniwal, D., & Sekimoto, Y. (2022). *RDD2022: A multi-national image dataset for automatic road damage detection* (arXiv:2209.08538). arXiv. <https://doi.org/10.48550/arXiv.2209.08538>

Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. *Monthly Weather Review, 78*(1), 1–3. [https://doi.org/10.1175/1520-0493(1950)078\<0001:VOFEIT\>2.0.CO;2](https://doi.org/10.1175/1520-0493(1950)078%3C0001:VOFEIT%3E2.0.CO;2)

Draelos, R. L., & Carin, L. (2020). *Use HiResCAM instead of Grad-CAM for faithful explanations of convolutional neural networks* (arXiv:2011.08891). arXiv. <https://doi.org/10.48550/arXiv.2011.08891>

Efron, B., & Tibshirani, R. J. (1993). *An introduction to the bootstrap*. Chapman & Hall.

Feng, C., Zhong, Y., Gao, Y., Scott, M. R., & Huang, W. (2021). TOOD: Task-aligned one-stage object detection. In *Proceedings of the IEEE/CVF International Conference on Computer Vision* (pp. 3490–3499). <https://doi.org/10.1109/ICCV48922.2021.00349>

Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. In *Proceedings of the 34th International Conference on Machine Learning* (pp. 1321–1330). PMLR. <https://proceedings.mlr.press/v70/guo17a.html>

Gupta, A., Dollár, P., & Girshick, R. (2019). LVIS: A dataset for large vocabulary instance segmentation. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition* (pp. 5351–5359). <https://doi.org/10.1109/CVPR.2019.00550>

Jocher, G., & Qiu, J. (2024). *Ultralytics YOLO11* (Version 11.0.0) [Computer software]. <https://github.com/ultralytics/ultralytics>

Küppers, F., Kronenberger, J., Shantia, A., & Haselhoff, A. (2020). Multivariate confidence calibration for object detection. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops* (pp. 1322–1330). <https://doi.org/10.1109/CVPRW50498.2020.00171>

Lin, T.-Y., Maire, M., Belongie, S., Hays, J., Perona, P., Ramanan, D., Dollár, P., & Zitnick, C. L. (2014). Microsoft COCO: Common objects in context. In *Computer Vision – ECCV 2014* (pp. 740–755). Springer. <https://doi.org/10.1007/978-3-319-10602-1_48>

Maeda, H., Sekimoto, Y., Seto, T., Kashiyama, T., & Omata, H. (2018). Road damage detection and classification using deep neural networks with smartphone images. *Computer-Aided Civil and Infrastructure Engineering, 33*(12), 1127–1141. <https://doi.org/10.1111/mice.12387>

Muhammad, M. B., & Yeasin, M. (2020). Eigen-CAM: Class activation map using principal components. In *2020 International Joint Conference on Neural Networks (IJCNN)* (pp. 1–7). IEEE. <https://doi.org/10.1109/IJCNN48605.2020.9206626>

Naeini, M. P., Cooper, G. F., & Hauskrecht, M. (2015). Obtaining well calibrated probabilities using Bayesian binning. In *Proceedings of the AAAI Conference on Artificial Intelligence, 29*(1), 2901–2907. <https://doi.org/10.1609/aaai.v29i1.9602>

Petsiuk, V., Das, A., & Saenko, K. (2018). RISE: Randomized input sampling for explanation of black-box models. In *Proceedings of the British Machine Vision Conference (BMVC)*. <http://bmvc2018.org/contents/papers/1064.pdf>

Platt, J. C. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. In A. J. Smola, P. Bartlett, B. Schölkopf, & D. Schuurmans (Eds.), *Advances in large margin classifiers* (pp. 61–74). MIT Press.

Redmon, J., Divvala, S., Girshick, R., & Farhadi, A. (2016). You only look once: Unified, real-time object detection. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition* (pp. 779–788). <https://doi.org/10.1109/CVPR.2016.91>

Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. In *Proceedings of the IEEE International Conference on Computer Vision* (pp. 618–626). <https://doi.org/10.1109/ICCV.2017.74>

Wilcoxon, F. (1945). Individual comparisons by ranking methods. *Biometrics Bulletin, 1*(6), 80–83. <https://doi.org/10.2307/3001968>

Zadrozny, B., & Elkan, C. (2002). Transforming classifier scores into accurate multiclass probability estimates. In *Proceedings of the Eighth ACM SIGKDD International Conference on Knowledge Discovery and Data Mining* (pp. 694–699). <https://doi.org/10.1145/775047.775151>

Zhou, B., Khosla, A., Lapedriza, A., Oliva, A., & Torralba, A. (2016). Learning deep features for discriminative localization. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition* (pp. 2921–2929). <https://doi.org/10.1109/CVPR.2016.319>

# Appendix A. Reproducibility {- #appendix}

The source code, final model, evaluation outputs and build scripts are available at <https://github.com/RabiiDowi/road-damage-detection-2026>. The image dataset (RDD2022) is not included and must be downloaded separately (Arya et al., 2022). All results in this report are read from files under `outputs/evaluation/`; no number was typed by hand into the evaluation pipeline. The main artefacts are listed below.

: {{tbldef:artefacts}} Main artefacts and where to find them.

| Artefact | Location |
|:---|:---|
| Final weights (SHA-256 `6aac96cb…`) | `models/yolo11s_rdd_expanded640.pt` |
| Calibration sidecar | `models/yolo11s_rdd_expanded640.calibration.json` |
| Final evaluation, calibration, thresholds | `outputs/evaluation/final_model/final_evaluation.json` |
| Reliability, latency, severity checks | `outputs/evaluation/final_model/` |
| Session analyses and bootstrap comparisons | `outputs/evaluation/kaggle_session1–4/` |
| Deletion test | `outputs/evaluation/yolo11s_rdd_expanded640/xai_v2/` |
| Training runs (curves, arguments) | `outputs/kaggle/rdd-auto/` |
| Finalisation scripts | `ml/finalize/` |
| Application tests | `backend/tests/` (78 tests) |

The application starts with `./start.sh` and is served at `http://localhost:8000`.
