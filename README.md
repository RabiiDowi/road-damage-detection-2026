# Explainable AI-Based Road Damage Detection, Severity Assessment, Maintenance Recommendation and Geospatial Mapping

A master's-level AI project. Upload a road photo and the system:

## Quick start (one command)

```bash
./start.sh
```

Then open **<http://localhost:8000>**. This single process serves the API and the web interface.
On the first run the script creates `.venv` and builds the interface if they are missing; after
that it starts in a few seconds. Use `PORT=9000 ./start.sh` for another port.

**Final deployed model:** calibrated YOLO11s, `models/yolo11s_rdd_expanded640.pt`, with
SHA-256 `6aac96cb…3cc6de2` and calibration `models/yolo11s_rdd_expanded640.calibration.json`.
- Pooled Czech+India+Japan+US test: mAP50 0.605, F1 0.607, ECE 0.137 → 0.013 after calibration.
- Measured results are in `outputs/evaluation/final_model/FINAL_RESULTS_TABLES.md` and on the
  app's **Model** page.
- The section "Results at a glance" below describes the earlier YOLO11n development stage on the
  Czech+India test split.


1. **detects** potholes and three crack types with a fine-tuned **YOLO11** detector,
2. draws **bounding boxes** with class and confidence,
3. estimates a **severity** level (Low / Medium / High) with transparent, calibrated rules,
4. produces a per-detection **explainability heatmap** (HiResCAM, validated by a deletion test),
   and shows the **calibrated confidence** next to the raw score, with a "verify manually" flag below 50%,
5. gives a **suggested maintenance action** for each defect,
6. stores the result with optional **latitude/longitude**,
7. shows all reports on an **interactive OpenStreetMap** (Leaflet),
8. keeps a **history** of reports that can be reviewed and deleted.

```
ROAD IMAGE → DAMAGE DETECTION → SEVERITY → EXPLAINABILITY → MAINTENANCE SUGGESTION → LOCATION → MAP
```

> **Research question.** How effectively can a lightweight computer-vision model detect road
> damage while maintaining sufficient speed and interpretability for a practical road-monitoring
> system?
> **Secondary question.** What trade-off exists between detection accuracy and inference speed
> for lightweight road-damage detection models?

## Results at a glance

All numbers are measured on the held-out **test split** (452 images, 795 boxes). It was never seen
in training or model selection, and it is byte-identical for every model below. All models were
evaluated with the same script (`ml/evaluate.py`). Two evaluation conventions are used:
- **mAP** comes from the Ultralytics validator: conf 0.001, NMS IoU 0.6, IoU-ordered matching.
- **P/R/F1 "at 0.25"** come from the deployed pipeline: conf 0.25, NMS IoU 0.5, greedy IoU-0.5 matching.

Latency is end-to-end `predict()` at batch 1 on an Apple M1, at each model's own input
size.

The project has three trained models:
- **baseline YOLO11n**: the first complete model, 2,098 training images, 512 px, 25 epochs;
- **YOLO11s**: same recipe as the baseline, larger network;
- **final YOLO11n**: deployed, the "full640" recipe.

| | Baseline YOLO11n | YOLO11s | **Final YOLO11n (deployed)** |
|---|---|---|---|
| Training recipe | 2,098 imgs · 512 px · 25 ep | same as baseline | **3,301 imgs + oversampling · 640 px · 60 ep** |
| Parameters / file size | 2.6 M / 5.5 MB | 9.4 M / 19.2 MB | **2.6 M / 5.5 MB** |
| mAP@50 | 0.343 | 0.327 | **0.417** |
| mAP@50:95 | 0.133 | 0.120 | **0.160** |
| At conf 0.25: precision / recall / F1 | 0.559 / 0.268 / 0.362 | 0.587 / 0.252 / 0.352 | **0.562 / 0.390 / 0.460** |
| Correct / false / missed boxes at 0.25 | 213 / 168 / 582 | — | **310 / 242 / 485** |
| Latency, M1 GPU (MPS) | 11.5 ms (≈ 87 FPS) | 22.3 ms | **16.0 ms (≈ 62 FPS)** |
| Latency, M1 CPU | 41.1 ms (≈ 24 FPS) | 80.4 ms | **54.5 ms (≈ 18 FPS)** |
| Training time (M1) | 57 min | 95 min | 289 min |

| Per class (test boxes) | mAP@50 baseline → final | Recall @0.25 baseline → final |
|---|---|---|
| Longitudinal crack (267) | 0.389 → **0.450** | 0.27 (71) → **0.39 (103)** |
| Transverse crack (73) | 0.177 → **0.279** | 0.03 (2) → **0.34 (25)** |
| Alligator crack (174) | 0.493 → **0.523** | 0.45 (79) → **0.51 (88)** |
| Pothole (281) | 0.312 → **0.415** | 0.22 (61) → **0.33 (94)** |

![Model comparison](outputs/evaluation/model_comparison.png)

**How the final model was obtained.** The baseline was limited by data, not by model size:
YOLO11s gave no gain over YOLO11n (−0.016 mAP@50 at 3.5× the size and ~2× the latency). So the
improvement experiment kept YOLO11n and changed four things at once:
- **more data:** all remaining labelled positives of the downloaded Czech/India data, giving
  +63% training boxes, with frames near val/test images excluded to prevent leakage;
- **640 px input:** close to the native 600–720 px, instead of 512;
- **longer training:** 60 epochs with early stopping, instead of 25;
- **repeat-factor sampling:** images with transverse cracks are seen ~2.6× per epoch.

Validation and test sets are byte-identical to the baseline's
([ml/experiments/full640/README.md](ml/experiments/full640/README.md)).

**Is the gain real?** A paired bootstrap that reuses the exact per-image matches behind the headline
metrics (it reproduces 0.343 / 0.417 exactly before resampling; 2,000 resamples of 25-frame groups)
gives these final-minus-baseline differences, with 95% confidence intervals:

| Metric | Difference | 95% CI |
|---|---|---|
| mAP@50 | **+0.074** | [+0.043, +0.110] |
| mAP@50:95 | +0.027 | [+0.011, +0.045] |
| Recall at 0.25 | +0.12 | [+0.09, +0.15] |
| F1 at 0.25 | +0.10 | [+0.07, +0.13] |
| Transverse-crack recall | +0.32 | [+0.20, +0.44] |
| Precision at 0.25 | +0.00 | [−0.04, +0.05] |

So the gain is beyond test-sampling noise, and it comes from **finding more damage at unchanged
precision**. An earlier bootstrap reported +0.09. It used a different matching rule and did not
reproduce the headline values, so it was replaced
([docs/AUDIT_RESPONSE.md](docs/AUDIT_RESPONSE.md) §2.2). The gain holds in both countries' test
images separately (§2.3).

**What it cannot claim:**
- *Which* of the four changes caused the gain. There is no single-factor ablation.
- Anything about training-seed variance, since there was one run per recipe.
- Anything about transfer to other countries or cameras: the test is a within-dataset hold-out.

The cost is ~1.4× inference latency and 5× training time. The model file size is unchanged.

**Explainability (corrected deletion test v2, 40 test images; [§2.1](docs/AUDIT_RESPONSE.md)).** The
per-detection heatmap is HiResCAM-style detection Grad-CAM. We grey out exactly 1–20% of the image,
ranked by each heatmap, and measure the drop of the raw detection score. Final model, 66 detections:

| Pixels deleted | Grad-CAM | Box-matched random | EigenCAM | Global random |
|---|---|---|---|---|
| 1% | **0.95** | 0.78 | 0.13 | 0.04 |
| 10% | **1.00** | 0.98 | 0.38 | 0.27 |

* Grad-CAM points at the evidence far better than EigenCAM or a random map. After deleting 1% of the
  image, the detection is gone at 0.25 in 97% of cases, vs 11% for random.
* However, a random map that deletes the **same number of pixels inside the box** is almost as
  destructive. Grad-CAM's extra advantage (+0.17 at 1%, 95% CI [+0.10, +0.25]) is significant but
  small, and disappears by 5–10%.
* So the faithfulness shown is mostly "the evidence is inside the detected box". The evidence that
  Grad-CAM finds the specific pixels within the box is weak. The baseline model shows the same
  pattern.
* An earlier version of this test greyed out the whole image because of a thresholding bug, and
  reported "100% removal". Those numbers are invalid and are no longer cited
  (`outputs/evaluation/XAI_V1_INVALID.md`).

**Answers to the research questions.**
1. *How effectively can a lightweight model detect road damage while staying fast and
   interpretable?* A 2.6 M-parameter YOLO11n reaches 0.42 mAP@50 on a difficult two-country
   dataset, trained on a laptop. It runs in real time (16 ms GPU / 55 ms CPU). Its per-detection
   explanations reliably point at the detected region, but they are only weakly specific within it. Recall at the default threshold (0.39) is
   still too low for autonomous inspection, so it is suitable as a **screening aid with human
   verification**.
2. *Accuracy vs speed trade-off:* a larger network (YOLO11s) doubled latency for no accuracy
   gain. More data, a longer schedule and near-native resolution on the *same* small network
   raised mAP@50 by +0.07 at 1.4× latency. In this data-limited regime, accuracy is bought far
   more cheaply with data and training than with model size.

Full analysis: [docs/AI_PHASE_REPORT.md](docs/AI_PHASE_REPORT.md). Presentation pack (summary, slides, Q&A, demo
script, figures, screenshots): [presentation/](presentation/README.md). Deployed model card:
[models/FINAL_MODEL.md](models/FINAL_MODEL.md). The baseline is reproducible with the frozen config
`ml/experiments/baseline512/`.

---

## Contents
- [Architecture](#architecture)
- [Features](#features)
- [Technology stack](#technology-stack)
- [Repository structure](#repository-structure)
- [Dataset](#dataset)
- [Model](#model)
- [Explainability](#explainability)
- [Severity and maintenance suggestions](#severity-and-maintenance-suggestions)
- [Installation](#installation)
- [Dataset setup](#dataset-setup)
- [Training](#training)
- [Evaluation](#evaluation)
- [Running inference (CLI)](#running-inference-cli)
- [Backend setup](#backend-setup)
- [Frontend setup](#frontend-setup)
- [Running the full application](#running-the-full-application)
- [Testing](#testing)
- [Limitations](#limitations)
- [Future improvements](#future-improvements)

## Architecture

```mermaid
flowchart LR
    subgraph Client["React + Vite frontend"]
        U[Analyze page] -->|image + lat/lon| API
        M[Map page<br/>Leaflet + OpenStreetMap] --> API
        H[History / Report details] --> API
        D[Dashboard] --> API
    end
    subgraph Server["FastAPI backend"]
        API[REST API] --> SVC[Analysis service]
        SVC --> DB[(SQLite<br/>reports, detections)]
        SVC --> FS[(Image storage)]
    end
    subgraph Core["roaddamage core library"]
        SVC --> DET[YOLO11 detector]
        SVC --> XAI[Detection Grad-CAM]
        SVC --> SEV[Severity rules]
        SVC --> REC[Maintenance rules]
    end
    subgraph Offline["Offline ML pipeline"]
        DL[download] --> PR[prepare + verify] --> TR[train] --> EV[evaluate + compare + XAI test]
        TR --> W[(models/*.pt)] --> DET
    end
```

More detail (request sequence, database ER diagram, design principles) is in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Features

| Area | What is implemented |
|---|---|
| Data | Partial download of RDD2022 (only the selected countries), VOC→YOLO conversion, rare-class-aware subset sampling, leakage-aware grouped split, enlarged training set with frame-group leakage guard and repeat-factor sampling, integrity checker |
| Model | Transfer learning of COCO-pretrained YOLO11n and YOLO11s; baseline vs improved (full640) recipe; frozen, reproducible baseline config |
| Evaluation | Precision, recall, mAP@50, mAP@50:95 (overall + per class), confusion matrix (Ultralytics, built at conf 0.001 like mAP, so it shows class confusions, not deployed-threshold recall), PR/F1 curves, TP/FP/FN example galleries, operating-point counts, latency (GPU/CPU), model size; three-model comparison table and plot; per-confidence-range precision; paired bootstrap vs baseline |
| XAI | Per-detection Grad-CAM (HiResCAM variant) on the neck feature maps; EigenCAM baseline; deletion test at 1–20% against global and box-matched random controls (v2) |
| Severity | Size metric per damage type, thresholds calibrated on GT box distribution, cluster escalation, low-confidence verification flag, human-readable trace |
| Recommendation | YAML rule table (type × severity → action + priority) labelled "Suggested maintenance action" with disclaimer |
| Backend | FastAPI: `/health`, `/api/detect`, `/api/reports`, `/api/reports/{id}` (GET/DELETE), `/api/statistics`, `/api/model`; validation, error handling, logging |
| Database | SQLite via SQLAlchemy, `reports` 1–N `detections` |
| Frontend | React + Vite: Dashboard, Analyze (upload, preview, lat/lon, "Use Current Location"), Map, History, Report details; Original / Detection / Explanation comparison |
| Map | Leaflet + OpenStreetMap, severity-coloured markers, popups with thumbnail and link |

## Technology stack

* **AI / backend:** Python 3.12, PyTorch, Ultralytics YOLO11, OpenCV, NumPy, Pandas, Matplotlib, FastAPI, SQLAlchemy, Pydantic
* **Frontend:** React 18, Vite, React Router, Leaflet / React-Leaflet, plain responsive CSS
* **Map data:** OpenStreetMap tiles (no API key)
* **Database:** SQLite

## Repository structure

```
road_damage_detection_2026/
├── ml/
│   ├── roaddamage/              # core library (pip install -e .)
│   │   ├── config.py            # YAML config + path/device helpers
│   │   ├── detector.py          # YOLO wrapper (ModelNotAvailableError if weights missing)
│   │   ├── explainability.py    # detection Grad-CAM + EigenCAM
│   │   ├── severity.py          # rule-based severity
│   │   ├── recommendation.py    # rule-based maintenance suggestions
│   │   ├── visualization.py     # boxes, heatmap overlays, panels
│   │   └── pipeline.py          # RoadDamageAnalyzer: image -> full result
│   ├── configs/                 # config.yaml (deployed), severity.yaml, recommendations.yaml
│   ├── experiments/
│   │   ├── baseline512/         # frozen config of the baseline YOLO11n (reproducible comparison point)
│   │   ├── full640/             # improvement experiment: config, run script, analysis scripts, README
│   │   ├── audit/               # checks and analyses added after the Dec 2026 audit (docs/AUDIT_RESPONSE.md)
│   │   └── legacy/              # superseded v1 XAI script (kept to document a fixed bug)
│   ├── download_dataset.py      # partial RDD2022 download (HTTP range requests)
│   ├── prepare_dataset.py       # VOC -> YOLO, 3,000-image baseline subset, grouped split
│   ├── prepare_experiment_dataset.py  # enlarged train set (same val/test) + repeat-factor sampling
│   ├── verify_dataset.py        # integrity checks
│   ├── analyze_box_sizes.py     # severity threshold calibration
│   ├── train.py / evaluate.py / compare_models.py / evaluate_explainability.py
│   ├── inference.py             # CLI: full pipeline on images
│   └── notebooks/               # results walkthrough notebook
├── backend/
│   ├── app/{api,services,models,database,schemas,utils}/ + main.py, config.py
│   └── tests/                   # pytest: API, DB, severity, recommendation, XAI, dataset leakage
├── frontend/                    # React + Vite app
├── data/                        # raw/ and processed/ (not committed), README.md
├── models/                      # *.pt weights (not committed) + FINAL_MODEL.md model card
├── outputs/                     # predictions/, explanations/, evaluation/, samples/ (deployed model);
│                                # baseline_yolo11n/ (archived baseline outputs); experiments/full640/
├── presentation/                # summary, slides, Q&A, demo script, figures, screenshots
├── docs/                        # ARCHITECTURE, EXPLAINABILITY, SEVERITY..., EVALUATION_REPORT, TESTING
├── DEVELOPMENT_NOTES.md
├── pyproject.toml, .env.example, .gitignore
```

## Dataset

**RDD2022** (Arya et al., CRDDC 2022, CC BY 4.0). This project uses the **Czech** and **India**
subsets (≈780 MB instead of the 13 GB archive), mapped to four classes:

| RDD code | Class |
|---|---|
| D00 | longitudinal_crack |
| D10 | transverse_crack |
| D20 | alligator_crack |
| D40 | pothole |

**Baseline subset:** 3,000 images (2,700 with damage, 300 background), split 70/15/15 by groups
of 25 consecutive frames, so near-identical neighbouring frames do not leak into the test set.
This gives train / val / test = 2,098 / 450 / 452 images.

**Deployed model's training set** (`data/processed/rdd_full640`):
- The same 450 val and 452 test images, byte for byte.
- The training set is enlarged to **3,301 images**: all 2,098 baseline training images, plus the
  1,095 remaining labelled images *with damage*, plus 108 background images (keeping 10%).
- Every frame in the same 25-frame group as a val/test image is excluded (2,400 images) to
  prevent leakage.
- Training boxes: longitudinal 1,759 · transverse 329 · alligator 1,496 · pothole 2,345, up
  from 1,212 / 324 / 804 / 1,304.
- The downloaded Czech/India data contains almost no further transverse cracks (+5).
  **Repeat-factor sampling** (Gupta et al., LVIS 2019, t = 0.5) therefore shows transverse-crack
  images ~2.6× per epoch, giving 4,093 samples per epoch.

Full details, licence, manual download instructions and how to change classes:
[data/README.md](data/README.md).

## Model

* **Deployed (final): YOLO11s, expanded640 recipe** (`models/yolo11s_rdd_expanded640.pt`,
  9.4 M parameters, promoted 11 Dec 2026).
  - Trained on Czech, India, Japan and US data on free Kaggle GPUs, and selected on validation
    only.
  - Comes with a per-class Platt calibration sidecar, which is applied only when its SHA-256
    matches the weights.
* **Previous deployed: YOLO11n, full640 recipe** (`models/yolo11n_rdd_full640.pt`, 2.6 M
  parameters, promoted 10 Dec 2026), kept unchanged. It is set in one place, `model.default_weights` in
  `ml/configs/config.yaml`; the backend and tests read it from there, and `MODEL_PATH` overrides
  it. Model card with checksums: [models/FINAL_MODEL.md](models/FINAL_MODEL.md).
* **Baseline: YOLO11n** (`models/yolo11n_rdd.pt`): the original 512 px / 25-epoch model. Kept
  unchanged as the comparison point; reproduce it with the frozen config
  `ROADDAMAGE_CONFIG_DIR=ml/experiments/baseline512`. **YOLO11s** (9.4 M) was trained with the
  baseline recipe and was *not* more accurate than the baseline YOLO11n.
* **Transfer learning:** start from COCO-pretrained weights (backbone and neck transferred), with
  a new 4-class head; the whole network is fine-tuned.
* Deployed training settings (`ml/configs/config.yaml`):
  - 60 epochs (best epoch 51), early-stopping patience 15, cosine LR
  - 640 px, batch 8 (nominal batch 64 via gradient accumulation)
  - optimizer `auto` (AdamW, lr0 0.00125), mosaic (off for the last 5 epochs), seed 42, AMP off
  - repeat-factor sampling through the `train.txt` image list

  The baseline used 25 epochs, 512 px, batch 16 and patience 10. AMP off and batch 8 at 640 px
  were chosen after benchmarking on the 8 GB Apple M1 (see DEVELOPMENT_NOTES.md).
* Output per detection: class, confidence and box `[x1, y1, x2, y2]` in original image pixels.

## Explainability

**Method: detection-targeted Grad-CAM (HiResCAM variant).** For each final detection, the raw
YOLO prediction (anchor) that produced it is located, and the gradient of its class **logit** is
taken with respect to the three neck feature maps feeding the Detect head (P3/P4/P5, strides
8/16/32). The element-wise product *gradient × activation* (ReLU, summed over channels) gives
an **instance-specific** map per scale. The scales are normalised, averaged and projected back
onto the image. **EigenCAM** (gradient-free, class-agnostic) is provided as a baseline.

Why not plain Grad-CAM: YOLO has thousands of candidate outputs and a non-differentiable NMS
step, and channel-averaged Grad-CAM weights mix the evidence of all objects. The full rationale,
the layers analysed and the limitations are in [docs/EXPLAINABILITY.md](docs/EXPLAINABILITY.md).
A **deletion test** checks the heatmaps quantitatively against a random baseline (see results).

> Heatmaps show where the model's evidence for a detection is concentrated. They do **not**
> prove causal reasoning.

## Severity and maintenance suggestions

* **Metric per type:** `area_ratio` (box area / approximate road area) for potholes and alligator
  cracks; `length_ratio` (box extent / road-region width or height) for longitudinal and
  transverse cracks. Road area ≈ the lower 60% of a dash-cam frame.
* **Thresholds:** Low < p50 ≤ Medium < p85 ≤ High of the metric over ground-truth training
  boxes (`ml/analyze_box_sizes.py`). They are in `ml/configs/severity.yaml`, not in code.
* **Escalation:** +1 level when at least 2 other defects are nearby (clustered deterioration).
* **Confidence** never changes severity. Detections with confidence below 0.40 are flagged
  "needs verification".
* **Suggested maintenance action:** lookup in `ml/configs/recommendations.yaml`, e.g. pothole + High →
  "Urgent patching and inspection of the surrounding pavement and base layer".

These two layers are **prototype rules, not validated** against field measurements, and they are
not a professional engineering diagnosis. See
[docs/SEVERITY_AND_RECOMMENDATIONS.md](docs/SEVERITY_AND_RECOMMENDATIONS.md).

## Installation

Requirements: **Python 3.10–3.13** (PyTorch has no 3.14+ wheels yet), **Node.js 18+**, about 3 GB of free disk
(dataset subset + dependencies). A GPU is optional: Apple Silicon (MPS) and CUDA are used automatically.

```bash
git clone <repo-url> road_damage_detection_2026 && cd road_damage_detection_2026
python3.12 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r backend/requirements.txt
pip install -e .                       # installs the shared `roaddamage` core library
cp .env.example .env                   # optional: change model path, storage, CORS
```

All commands below are run **from the repository root** with the venv activated.

## Dataset setup

```bash
python ml/download_dataset.py          # ~780 MB: Czech + India from RDD2022 (range requests, no 13 GB download)
ROADDAMAGE_CONFIG_DIR=ml/experiments/baseline512 python ml/prepare_dataset.py   # baseline 3,000-image subset, grouped 70/15/15 split
python ml/prepare_experiment_dataset.py   # deployed model's dataset: same val/test, enlarged train set + oversampling
ROADDAMAGE_CONFIG_DIR=ml/experiments/baseline512 python ml/verify_dataset.py    # integrity checks; GT visualisations
python ml/analyze_box_sizes.py         # (optional) severity-threshold calibration plot
```

If the automatic download fails, see [data/README.md](data/README.md) for the manual route
(`--from-zip` with the full figshare archive).

## Training

```bash
# deployed recipe (full640): ~4.8 h on an Apple M1 -> models/yolo11n_rdd_full640.pt, outputs/runs/yolo11n_rdd_full640/
python ml/train.py --model yolo11n
python ml/train.py --model yolo11n --resume        # continue an interrupted run
# the run that produced the deployed weights, with auto-resume (outputs in outputs/experiments/full640/):
caffeinate -is ml/experiments/full640/run_full.sh
# baseline recipe (25 epochs, 512 px): ~1 h -> models/yolo11n_rdd.pt  (overwrites the archived baseline weights!)
ROADDAMAGE_CONFIG_DIR=ml/experiments/baseline512 python ml/train.py --model yolo11n
ROADDAMAGE_CONFIG_DIR=ml/experiments/baseline512 python ml/train.py --model yolo11s --batch 8   # ~1.6 h
python ml/train.py --model yolo11n --fraction 0.1 --epochs 1 --name smoke   # quick smoke test
```

The best checkpoint is copied to `models/<run name>.pt`. Training curves, label statistics and
batch previews are in `<runs_dir>/<run name>/`.

## Evaluation

```bash
python ml/evaluate.py                                   # deployed model at 640 px: metrics, curves, confusion matrix, TP/FP/FN, latency
python ml/evaluate_explainability.py                    # XAI deletion test v2 (1-20%, 4 heatmaps; ~25 min)
python ml/evaluate_explainability.py --weights models/yolo11n_rdd.pt --imgsz 512   # same for the baseline
python ml/experiments/full640/conf_analysis.py          # precision per confidence range at conf 0.25
python ml/experiments/audit/bootstrap_exact.py          # paired bootstrap with the headline conventions (image + frame-group)
python ml/experiments/audit/threshold_calibration.py    # val-chosen thresholds, reliability, Platt/isotonic
python ml/experiments/audit/per_country.py              # Czech vs India test metrics
python ml/experiments/audit/severity_provenance.py      # severity thresholds vs training distributions
python ml/experiments/audit/check_anchor_association.py # detection -> anchor association for XAI
python ml/compare_models.py --runs yolo11n_rdd yolo11s_rdd yolo11n_rdd_full640   # comparison table + plot
# baseline / YOLO11s at 512 px (writes into outputs/evaluation/yolo11n_rdd, yolo11s_rdd):
ROADDAMAGE_CONFIG_DIR=ml/experiments/baseline512 python ml/evaluate.py --weights models/yolo11n_rdd.pt
ROADDAMAGE_CONFIG_DIR=ml/experiments/baseline512 python ml/evaluate.py --weights models/yolo11s_rdd.pt
python ml/make_presentation_figures.py                  # presentation/figures from the results above
```

Outputs go to `outputs/evaluation/<run>/`. `ml/notebooks/results_walkthrough.ipynb` collects them for the
report/presentation.

## Running inference (CLI)

```bash
python ml/inference.py --source path/to/road.jpg
python ml/inference.py --source data/processed/rdd_subset/images/test --limit 10
python ml/inference.py --source road.jpg --xai-method eigencam
```

Example output:

```
=== India_005612.jpg  (2 detection(s)) ===
  #1 Alligator Crack  confidence 0.74  bbox [4.3, 488.5, 649.1, 716.5]  severity High
     Suggested maintenance action: Full-depth repair or resurfacing; structural inspection recommended. (priority: urgent)
     XAI: gradcam, heatmap mass inside box 94%
  #2 Pothole  confidence 0.54  bbox [371.5, 510.5, 453.3, 545.8]  severity Low
     Suggested maintenance action: Monitor and schedule minor patching. (priority: routine)
     XAI: gradcam, heatmap mass inside box 93%
```

For each image it writes `outputs/predictions/<name>_detection.jpg`, `<name>_panel.jpg`
(original | detection | explanation), `<name>.json`, and `outputs/explanations/<name>_explanation.jpg`
plus one heatmap per detection.

## Backend setup

```bash
uvicorn app.main:app --app-dir backend --reload --port 8000
```

* Interactive API docs: <http://localhost:8000/docs>
* The model is loaded (and warmed up) at startup from `MODEL_PATH` (default: `model.default_weights` in `ml/configs/config.yaml`, i.e. `models/yolo11s_rdd_expanded640.pt`).
  If it is missing, the server still starts: `/health` reports `"model_loaded": false` with the reason, and
  `/api/detect` returns **503**. There are no mock predictions.
* Data: SQLite at `backend/storage/road_damage.db`; images under `backend/storage/` (served at `/media/...`).

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | status, model loaded?, DB status |
| GET | `/api/model` | model info, classes, thresholds, severity rules in force |
| POST | `/api/detect` | multipart `image` (+ optional `latitude`, `longitude`) → full report (201) |
| GET | `/api/reports` | list; filters `severity`, `damage_type`, `has_location`, `limit`, `offset` |
| GET | `/api/reports/{id}` | report with all detections |
| DELETE | `/api/reports/{id}` | delete report, detections and image files (204) |
| GET | `/api/statistics` | counts by class, severity, priority; reports with location |

Example:

```bash
curl -F "image=@road.jpg" -F latitude=50.0755 -F longitude=14.4378 http://localhost:8000/api/detect
```

Validation: JPEG/PNG/WEBP/BMP only, ≤ 15 MB, 32–8000 px, decodable; latitude/longitude both or neither,
within range. Errors return 422 with a readable `detail`.

## Frontend setup

```bash
cd frontend
npm install
npm run dev            # http://localhost:5173 (proxies /api, /media, /health to :8000)
npm run build          # production build in frontend/dist
```

To use a backend on another host, set `VITE_API_URL` in `frontend/.env` and add the frontend origin to
`CORS_ORIGINS` in the root `.env`.

## Running the full application

Simplest: `./start.sh`, then open <http://localhost:8000>. For development with hot reload, use two
terminals instead.

Terminal 1 (backend):

```bash
source .venv/bin/activate
uvicorn app.main:app --app-dir backend --port 8000
```

Terminal 2 (frontend):

```bash
cd frontend && npm run dev
```

Open <http://localhost:5173>.

Optional demo data:
- Uses real held-out test images: Czech+India, Japan, US and the unseen China MotorBike set.
- The images go through the real API.
- Coordinates are **illustrative**, near a city in each image's country, because RDD2022 has no
  GPS.

```bash
python backend/scripts/seed_demo.py --per-set 4
```

The demo reports made with the previous YOLO11n model are archived in
`backend/storage_archive_yolo11n_full640/`.

## Testing

```bash
python -m pytest           # 78 tests: severity, recommendations, API, validation, DB, real-model upload, calibration, performance endpoint, web UI serving
```

Manual checklist: [docs/TESTING.md](docs/TESTING.md).

## Limitations

**Detection**
* Moderate accuracy (test mAP@50 0.42 for the deployed model) and **recall at the default threshold of only 0.39**:
  most defects are found less than half the time, especially small, distant or low-contrast ones. A "no damage"
  result is not proof of an intact road. Transverse cracks improved from 2/73 to 25/73 found, but remain the
  weakest class by mAP (0.28). The data contains only 329 labelled transverse-crack training boxes.
* Most accepted detections are low-confidence. 47% score 0.25–0.39, where precision is only 0.41. These are
  flagged "needs verification" in the app.
* The improvement over the baseline comes from a **package** of four changes. It cannot be attributed to one
  factor: there is no ablation, and one run per recipe means training-seed variance is unmeasured.
* Trained on an 8 GB laptop: YOLO11n, 3,301 training images, 640 px. Validation mAP@50 plateaued around 0.41 from
  epoch ~47.
* **Domain shift:** only Czech and Indian dash-cam images. Other countries, road surfaces, camera heights, phone
  photos or drone views may perform worse. **Lighting and weather** (night, rain, wet roads, shadows, glare) are
  under-represented and affect detection.
* Bounding boxes poorly describe thin or diagonal cracks. Nested duplicate boxes can occur.

**Severity**
* **Image-based severity cannot measure physical depth**, which is central to pothole severity in engineering standards.
* **Camera perspective changes apparent size:** defects near the camera look larger. There is no perspective correction.
* Severity is the **apparent extent of the damage in the image**, not engineering severity. Thresholds are a
  relative scale (p50/p85 of the *baseline* training boxes, kept frozen for comparability; on the deployed model's
  training set the linear-crack p85 would be 0.39 instead of 0.36). They are **not validated** against field
  measurements.

**Explainability**
* Heatmaps are gradient-based **explanations of model attention/importance, not proof of causal reasoning**.
* Resolution is limited (stride 8), and gradients are a local linear approximation.
* The corrected deletion test shows that the heatmaps reliably point inside the detected box. A random deletion of
  the same pixel count inside the box is almost as damaging, so evidence of *within-box* specificity is weak.

**Recommendations**
* Rule-based **prototype suggestions**, **not a replacement for professional civil-engineering inspection**.

**System**
* Location is entered manually or comes from browser geolocation, which gives the position of the *device* and may
  not be where the photo was taken. EXIF GPS is not read.
* Single-process SQLite prototype: no authentication or rate limiting (anyone who can reach the API can delete
  reports), and requests are analysed one at a time. This is acceptable on localhost only.

**Evaluation and confidence**
* The test split is a within-dataset hold-out (Czech + India, frame-group split). It says nothing about other
  countries or cameras.
* The confidence threshold 0.25 is the untuned default. On validation, 0.16 maximises F1 (test F1 0.475 vs 0.460,
  at 85% more false alarms). Scores are **under-confident** (test ECE 0.12, 0.05 after Platt scaling). Neither
  change has been deployed ([docs/AUDIT_RESPONSE.md](docs/AUDIT_RESPONSE.md) §2.4).
* Training used `deterministic=False` on MPS, so a retrained model will not be bit-identical. Exact package
  versions are in `requirements-lock.txt`.

## Future improvements

1. **Ablation** of the four full640 changes (baseline recipe at 60 epochs; full640 without oversampling), several
   seeds per recipe, and a leave-one-country-out test. Then train on more RDD2022 countries (e.g. Japan, which has
   many transverse cracks) on a CUDA GPU. Ranked proposals: [docs/AUDIT_RESPONSE.md](docs/AUDIT_RESPONSE.md) §3.
2. Replace boxes with **instance segmentation** (e.g. YOLO11-seg) for crack length/area, and add **road
   segmentation** to measure the real visible road area instead of the fixed lower-frame approximation.
3. **Perspective correction** (camera height/pitch or a homography) to estimate metric defect size; depth from
   stereo or monocular depth models for potholes.
4. Validate severity against expert ratings / PCI survey data; review recommendation rules with pavement engineers.
5. Stricter XAI evaluation beyond the box-matched control now used: smaller deletion fractions, insertion curves,
   blur instead of grey, D-RISE comparison, and a user study.
6. Read EXIF GPS automatically; video/dash-cam stream processing with de-duplication of repeated detections.
7. Authentication, PostgreSQL/PostGIS, background job queue, and export of reports (PDF/GeoJSON) for
   maintenance planning.

## Acknowledgements and licences

* RDD2022 dataset: Arya et al., CC BY 4.0.
* Ultralytics YOLO11 (AGPL-3.0); COCO-pretrained weights from Ultralytics.
* Map tiles © OpenStreetMap contributors (ODbL).
* Methods: Grad-CAM (Selvaraju et al., 2017), HiResCAM (Draelos & Carin, 2020), EigenCAM (Muhammad & Yeasin,
  2020), ODAM (Zhao et al., 2023).

