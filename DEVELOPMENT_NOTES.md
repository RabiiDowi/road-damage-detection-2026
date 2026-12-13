# Development notes

Running log of what was built, the decisions made, and what is known to work or not work.
Newest entries are at the bottom of each section.

## Environment (development machine)

* Apple M1, 8 GB RAM, about 6–8 GB free disk. macOS (Darwin 24.5).
* System Python is 3.15, which PyTorch does not support yet, so the project uses a **Python 3.12 venv** (`.venv`).
* torch 2.15 (MPS available), ultralytics 8.4.231, FastAPI 0.166, SQLAlchemy 2.1, Node 24.

## Phase 1: AI core

### Implemented
1. **Dataset download** (`ml/download_dataset.py`). The figshare archive is 13 GB, too large
   for the disk. It is one zip with *stored* per-country zips inside, so the script reads the
   central directory over HTTP range requests and streams only Czech (257 MB) and India (527 MB).
   The per-country S3 links in the upstream README return HTTP 403.
2. **Preparation** (`ml/prepare_dataset.py`): VOC→YOLO, class mapping from config, clipping and
   min-size filter, rare-class-aware weighted sampling, 70/15/15 split grouped by 25 consecutive
   frames (leakage control). Writes data.yaml, manifest.csv and stats.json.
3. **Verification** (`ml/verify_dataset.py`): 0 integrity problems on the 3,000-image subset.
   GT visualisations were checked by eye; boxes align with the cracks.
4. **Core library** `ml/roaddamage/` (pip-installable, `pip install -e .`), shared by the scripts and the backend:
   `config`, `detector`, `explainability`, `severity`, `recommendation`, `visualization`, `pipeline`.
5. **Explainability**: detection-targeted Grad-CAM (HiResCAM variant) on the P3/P4/P5 neck
   outputs, plus EigenCAM as a baseline. Smoke-tested on COCO YOLO11n: each final detection is
   matched to its raw anchor (IoU 1.0, identical score), and 78–97% of each map's mass lies inside
   its own box.
6. **Severity / recommendation** rules in YAML. Thresholds are calibrated on the GT box
   distribution (p50/p85) with `ml/analyze_box_sizes.py`. 29 unit tests pass.
7. **Training** (`ml/train.py`), **evaluation** (`ml/evaluate.py`), **model comparison**
   (`ml/compare_models.py`) and **XAI faithfulness** (`ml/evaluate_explainability.py`).

### Design decisions
| Decision | Why |
|---|---|
| YOLO11n (+ YOLO11s for comparison) | Current lightweight Ultralytics detector with a standard NMS head; its outputs suit per-detection gradient explanations. |
| Czech + India subset, 3,000 images | Disk (≈8 GB free) and training time on the M1; covers all 4 classes. |
| Grouped split | RDD frames are sequential; random splits leak near-duplicates into the test set. |
| imgsz 512, AMP off, batch 16 on MPS | Benchmarked: AMP on MPS was ~3× slower and swapped; 640/b16 swapped (12 s/iteration). 512/b16 runs at ~1.3 it/s. |
| Letterbox reproduces Ultralytics' minimal-padding rule | With square padding the explained anchor's score differed from the reported confidence (0.40 vs 0.62). It now matches exactly. |
| HiResCAM element-wise weighting (not channel-averaged Grad-CAM) | Keeps maps instance-specific when several defects are present. |
| Confidence does not alter severity | Confidence is not defect size. Low-confidence detections are flagged `needs_verification` instead. |
| Severity thresholds = p50 / p85 of GT box metrics | Avoids hand-tuned numbers; consistent ~50/35/15 split across classes. A relative scale, documented as such. |
| Length metric uses max(w/W, h/(H·road_frac)) | The first version divided vertical crack length by image width, which was inconsistent. |
| Severity calibration (p50/p85) | The first hand-picked thresholds made 55% of alligator cracks "High" but only 2–4% of linear cracks. |
| AMP off on MPS (`training.amp: auto`) | Smoke test with AMP: 12.3 s/iteration and swapping. Without AMP at 512 px: ~1.3 it/s. |

### Results (YOLO11n, test split)
mAP@50 0.343 · mAP@50:95 0.133 · P 0.40 · R 0.38 (best-F1 point) · at conf 0.25: P 0.56, R 0.27 ·
10.7–11.5 ms/img on MPS, 39.5–41.1 ms on CPU (two runs) · 5.5 MB. XAI deletion test: Grad-CAM drop 0.37 vs random 0.10
(beats random for 98% of detections); EigenCAM 0.03. Full report: docs/AI_PHASE_REPORT.md.

### Incidents
* The machine shut down during YOLO11n epoch 24/25. Resumed with `python ml/train.py --model yolo11n --resume`
  (Ultralytics restores optimizer/epoch state from last.pt). Ultralytics' `time` column restarts on resume, so the
  real wall-clock time (~57 min) was recorded by hand in training_yolo11n_rdd.json. Long runs are now started
  under `caffeinate -is` to prevent sleep.
* YOLO11s training was **paused at the user's request** (9 Dec, 13:11) after epoch 8/25 had finished and
  its checkpoint was written. It was later resumed with `--resume` and finished all 25 epochs (16:23).
  Total training time ≈ 95 min (38.3 + 57.1 min), corrected by hand in training_yolo11s_rdd.json.

### Model comparison and final choice
| | YOLO11n | YOLO11s |
|---|---|---|
| mAP@50 / mAP@50:95 (test) | **0.343 / 0.133** | 0.327 / 0.120 |
| Latency MPS / CPU | **11.5 / 41.1 ms** | 22.3 / 80.4 ms |
| Size / params | **5.5 MB / 2.6 M** | 19.2 MB / 9.4 M |

**Decision: YOLO11n is deployed.** YOLO11s brought no accuracy gain (better only on potholes) for
2× the latency and 3.5× the size. A single-seed gap of 0.016 mAP is within noise; YOLO11s is likely
more limited by the 25-epoch schedule. The deployed model is now defined only in
`ml/configs/config.yaml` (`model.default_weights`): `backend/app/config.py` and the test fixtures
read it from there (previously the backend hard-coded its own copy). `compare_models.py` no longer
needs `tabulate` and now reports per-class and operating-point metrics; its trade-off plot uses
zero-based axes so the small mAP gap isn't visually exaggerated.

## Phase 2: web application

### Implemented
* **Backend** (`backend/app`): FastAPI app factory with lifespan (DB init, model load + warm-up), routes
  `/health`, `/api/model`, `/api/detect`, `/api/reports` (list/filter/paginate), `/api/reports/{id}` GET/DELETE,
  `/api/statistics`; upload validation (type, size, decodability, dimensions, coordinates); 422/404/503/500 with
  readable messages; logging; images served at `/media`.
* **Database**: SQLite + SQLAlchemy 2. `road_damage_reports` 1–N `detections` (ON DELETE CASCADE, FK pragma on).
  Bounding boxes are stored as 4 float columns; report aggregates are denormalised for list/map queries.
  Files are removed when a report is deleted, and rolled back if the DB insert fails.
* **Frontend** (`frontend/`): React 18 + Vite 5 + React Router + React-Leaflet. Pages: Dashboard, Analyze,
  Map, History, Report. Original/Detection/Explanation comparison with per-detection heatmap switching;
  "Use Current Location"; severity-coloured CircleMarkers; filters; delete with confirmation; print view;
  responsive down to 375 px.
* **Demo seeding** (`backend/scripts/seed_demo.py`): real test images through the real API with illustrative
  coordinates (RDD has no GPS), clearly labelled as such.
* **Tests**: 44 passing (29 core rules + 15 API incl. the deployed-model guard, including a real-model upload → retrieve → delete cycle).

### Design decisions
| Decision | Why |
|---|---|
| Shared `roaddamage` package (pip -e) | The backend runs exactly the code that was evaluated; no duplication. |
| Model missing → 503 + health flag | Requirement: no fake predictions. The server still starts so the UI can explain the problem. |
| Inference serialised with a lock | The Grad-CAM explainer uses autograd on a shared module; a single-user prototype doesn't need parallelism. |
| Warm-up pass at startup | The first request otherwise took 5.4 s. |
| Vite dev proxy instead of CORS by default | Zero configuration for the demo; `VITE_API_URL` + `CORS_ORIGINS` for split hosting. |
| CircleMarkers instead of icon markers | Severity colours without image assets; avoids Leaflet's bundler icon-path problem. |
| Timestamps stored UTC, re-tagged on output | SQLite drops tzinfo; without this the UI showed times 2 h off. |

### Bugs found while testing the UI (fixed)
* Leaflet tiles showed seams because of the global `img {max-width:100%}`. Overridden inside `.leaflet-container`.
* History thumbnails collapsed to 0 px width (`max-width:100%` inside an auto-width table cell).

## Current working features
Everything in the README feature table works and was exercised end to end (CLI, API via curl/pytest, UI in a
browser at desktop and phone widths).

## Known issues
* Detection recall is moderate: 0.39 at conf 0.25 for the deployed model (baseline 0.27). Transverse cracks went
  from 2/73 to 25/73 found, but remain the weakest class by mAP@50 (0.28).
* 47% of accepted detections score 0.25–0.39, where precision is 0.41. The app flags them below 0.40.
* Severity uses a fixed "lower 60% of frame = road" approximation and no perspective correction.
* Nested duplicate boxes of the same class are not merged.
* `seed_demo.py` coordinates are illustrative, not real capture locations.
* Starlette prints a deprecation warning about `httpx` in the test client (harmless).

## Remaining tasks / next steps
1. Ablate the full640 changes (e.g. without oversampling) and run several seeds per recipe; add RDD2022 countries
   rich in transverse cracks (e.g. Japan) on a CUDA GPU; pick the threshold from the F1 curve.
2. Road segmentation + perspective correction for a physically meaningful severity.
3. Validate severity and recommendations with domain experts.

## Final freeze and presentation assets (9 Dec 2026; superseded by the promotion on 10 Dec, below)
* **Model frozen:** YOLO11n (`models/yolo11n_rdd.pt`, SHA-256 in `models/FINAL_MODEL.md`). Every code path reads
  `model.default_weights` from `ml/configs/config.yaml`; `test_backend_default_model_matches_config` guards this.
* **Final end-to-end check in the browser** (Analyze upload with coordinates → result → per-detection Grad-CAM →
  History → Map marker/popup → Report page): no browser console errors, and no backend errors other than the expected
  404 for the backend root `/` (which has no route).
* **Presentation pack:** `presentation/` (summary, slide outline, Q&A, demo script, backup checklist, figures,
  screenshots). Figures: `python ml/make_presentation_figures.py` (reads existing results only).
* **Screenshots** (both dev servers running; headless Chrome, separate profile):
  ```bash
  CH="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
  "$CH" --headless=new --hide-scrollbars --user-data-dir=/tmp/rd-chrome --window-size=1280,1100 \
        --virtual-time-budget=9000 --screenshot=presentation/screenshots/01_dashboard.png http://localhost:5173/
  ```
  (same for `/reports/<id>` at 1280×2300, `/history`, `/map`, `/analyze`).
* **Found while preparing the slides:** Ultralytics' confusion matrix is built at the validation confidence (0.001),
  so its diagonal is not the deployed-threshold recall. Documented in the AI-phase report, README and Q&A sheet.

## Improvement experiment and promotion (9–10 Dec 2026)
* **Why:** the baseline was data-limited, not capacity-limited (n ≈ s). A master's-level project should try a
  realistic improvement rather than stop at 0.34 mAP@50.
* **Experiment `full640`** (`ml/experiments/full640/`; outputs in `outputs/experiments/full640/`):
  - training set: 3,301 images (baseline 2,098); val/test byte-identical to the baseline's
  - 2,400 frames that share a 25-frame group with a val/test image were excluded, to prevent leakage
  - repeat-factor sampling (t = 0.5) via a `train.txt` list with repeated paths. Ultralytics keeps the
    duplicates (checked: the loader length is 4,093)
  - 640 px, batch 8, 60 epochs, patience 15
  - optimizer `auto` still picks AdamW (lr0 0.00125), because there are fewer than 10k iterations
* **Finding:** the baseline subset's inverse-frequency sampling had already used almost all transverse cracks.
  The rest of the downloaded data adds only 5, and its leftover images are 79% background, so the enlarged set
  keeps the 10% background share instead of adding 4,040 empty frames.
* **Quirk:** Ultralytics sorts the image list before applying `--fraction`, so a fractional smoke test takes
  the alphabetically first images (all Czech). This is harmless for full runs, which use all images and shuffle
  every epoch.
* **Quirk:** with `--epochs 1`, `close_mosaic=5` disables mosaic from the start of the smoke test.
* **Run:**
  - ≈ 4.8 min/epoch, MPS memory ~2.3 GB, swap peaked at ~3.2 GB of 4 GB with no slowdown
  - paused at the user's request after epoch 43 (wrapper killed first, then the trainer) and resumed with
    `run_full.sh resume`
  - `train.py` records only post-resume time, so `train_time_min` was corrected to 288.8 (same issue as YOLO11s)
* **Result:**
  - test mAP@50 0.343 → 0.417
  - recall at 0.25: 0.268 → 0.390; precision unchanged
  - transverse recall: 2/73 → 25/73
  - paired bootstrap 95% CI for ΔmAP@50: [+0.058, +0.127]. SUPERSEDED after the audit: the exact-convention
    frame-group bootstrap gives +0.074 [+0.043, +0.110]
  - the four changes are confounded; there is no single-factor attribution
* **Promotion (10 Dec):**
  - `models/yolo11n_rdd_full640.pt`, a copy of the experiment's `best.pt`, same SHA-256
  - `config.yaml` now uses the deployed dataset, training recipe and 640 px inference
  - `training.run_suffix: _rdd_full640` stops `python ml/train.py --model yolo11n` from overwriting the baseline
    run and weights
  - `prepare_dataset.py` refuses to write anywhere but `rdd_subset`
  - the backend's fallback path and the model-freeze test were updated deliberately
* **Baseline preserved:**
  - frozen config `ml/experiments/baseline512/`, an exact copy of the pre-promotion config
  - weights, `outputs/evaluation/yolo11n_rdd/`, `outputs/runs/yolo11n_rdd/`: unchanged, apart from an added
    `conf_analysis.json`
  - archived qualitative outputs and the baseline demo DB in `outputs/baseline_yolo11n/`
  - baseline-era figures and screenshots in `presentation/figures/baseline/` and `presentation/screenshots/baseline/`
  - `model_comparison_n_vs_s.*` keeps the old two-model table
* **Re-run after promotion:**
  - evaluation: identical accuracy to the experiment run; latency 16.0 ms MPS / 54.5 ms CPU
  - confidence analysis for both models
  - XAI deletion test: Grad-CAM drop 0.42 vs random 0.12; detection removed in 100% of cases. INVALID: see the
    audit section below
  - 3-model comparison, presentation figures, demo DB re-seed, end-to-end UI check, screenshots, 44 tests,
    frontend build
* **Demo:** `demo_images/India_005612.jpg` (Alligator 0.74 High + Pothole 0.54 Low, both true positives).
  `India_004320` is now Medium + Low (its crack box is shorter than with the baseline).

## Independent audit and corrections (10 Dec 2026)

An external audit (Codex) was verified point by point; see `docs/AUDIT_RESPONSE.md`. Engineering notes:

* **Bug found (not in the audit):**
  - `evaluate_explainability.delete_topk` thresholded at `np.quantile(hm, 1-k)` and deleted `hm >= thr`.
  - HiResCAM maps are ~95% exact zeros, so `thr == 0` and the whole image was greyed out.
  - Fixed with exact-k% ranking and random tie-breaking (`topk_mask`), plus a regression test.
  - v1 is archived in `ml/experiments/legacy/`; old outputs are kept and marked in `outputs/evaluation/XAI_V1_INVALID.md`.
* **XAI v2 (`ml/evaluate_explainability.py`):**
  - deletion at 5 fractions, with a box-matched random control;
  - raw scores read from `YOLOExplainer.raw_forward` (no NMS, no cut-off);
  - ~25 min per model on the M1 (CPU autograd + MPS predict).
* **Anchor association:**
  - `YOLOExplainer.match_anchors` is now one-to-one (the old rule had 1 collision in 552 detections);
  - `Explanation.anchor_index` is exposed.
* **Bootstrap:**
  - `ml/experiments/audit/bootstrap_exact.py` monkey-patches `DetMetrics.update_stats` to capture the
    validator's per-image `tp` (n × 10 IoUs), `conf`, `pred_cls` and `target_cls`;
  - it asserts exact re-aggregation before resampling;
  - the old greedy-matching bootstrap is marked superseded.
* **Discrepancy root cause:** the matching rule. Val batch 1 = batch 8; NMS 0.5 vs 0.6 is not the cause.
* **Threshold and calibration:** `ml/experiments/audit/threshold_calibration.py`
  - selection on val only;
  - Platt and isotonic fitted on val, ECE on test;
  - the deployed threshold is unchanged.
* **Wording:** the UI label is now "Severity basis (apparent size)"; the API and recommendation disclaimers mention
  apparent size. The frozen `ml/experiments/baseline512/recommendations.yaml` keeps the old disclaimer text (text
  only, no rule change).
* **Reproducibility:**
  - `requirements-lock.txt` (pip freeze);
  - `outputs/evaluation/audit/environment.json`;
  - scipy and scikit-learn added to `backend/requirements.txt`.
* **Tests:** 57 (+13 in `backend/tests/test_xai_and_data_integrity.py`).

