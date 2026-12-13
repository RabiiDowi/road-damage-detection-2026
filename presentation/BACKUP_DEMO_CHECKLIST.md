# Backup-demo checklist

Goal: the project can be presented completely even if the live servers, the network or the laptop
fail. Everything below already exists in the repository. It was regenerated on 10 Dec 2026 from
the deployed final model (`yolo11n_rdd_full640.pt`). The baseline-era versions are kept in
`figures/baseline/` and `screenshots/baseline/`.

## 1. Screenshots of working pages: `presentation/screenshots/`
- [x] `01_dashboard.png`: dashboard with statistics and recent reports
- [x] `02_report_13.png`: **exactly the live-demo result** (India_005612: Alligator Crack 74% High + Pothole 54% Low). Shows the summary, Original/Detection/Explanation, per-detection cards (severity basis, heatmap-in-box, suggested action), disclaimer and location map.
- [x] `03_history.png`: history table
- [x] `04_map.png`: OpenStreetMap with severity-coloured markers (Czech and Delhi clusters)
- [x] `05_analyze_empty.png`: upload page with location fields and "Use Current Location"

Regenerate the figures with `python ml/make_presentation_figures.py`. Regenerate the screenshots
with both servers running, using the headless-Chrome commands in `DEVELOPMENT_NOTES.md`.

## 2. Example detection images: `presentation/figures/`
- [x] `panel_India_005612.jpg`: alligator crack (High) + pothole (Low), both correct: **the live-demo image**
- [x] `panel_Czech_002041.jpg`: two longitudinal cracks + **one transverse crack**, all correct
- [x] `panel_India_004320.jpg`: the previous demo image (crack Medium + pothole Low)
- [x] `panel_India_006444.jpg`: two alligator cracks (shows the nested-box limitation)
- [x] `panel_Czech_000247.jpg`: longitudinal crack (Medium)
- [x] `example_tp_*.jpg`, `example_fp_*.jpg`, `example_fn_*.jpg`: true positive, false positive, missed detection (final model)
- [x] `dataset_ground_truth_example.jpg`: ground-truth annotation example

## 3. Grad-CAM outputs
- [x] `figures/gradcam_India_005612_det1.jpg`: heatmap of the alligator crack only
- [x] `figures/gradcam_India_005612_det2.jpg`: heatmap of the pothole only
- [x] `figures/xai_deletion_test.png`: corrected deletion test v2 (1–20% deleted). Final model at 1%: Grad-CAM score drop 0.95, box-matched random 0.78, EigenCAM 0.13, global random 0.04.
- [x] `figures/threshold_calibration.png`: val-chosen thresholds and reliability diagram (backup slide B8).
- [x] All other explanations: `outputs/explanations/` and `outputs/explanations/per_detection/`

## 4. Model comparison and results
- [x] `figures/final_results_table.png` and `presentation/final_results_table.md`: baseline vs YOLO11s vs final (overall, per-class mAP and recall, latency, size, training)
- [x] `figures/model_comparison.png`: metric bars and the latency-vs-mAP plot for all three models
- [x] `figures/confidence_ranges.png`: detections and precision per confidence range, baseline vs final
- [x] `figures/final_PR_curve.png`, `final_F1_curve.png`, `final_training_curves.png`
- [x] `figures/final_confusion_matrix_normalized.png` (built at conf 0.001, see the Q&A sheet)
- [x] `figures/severity_metric_distribution.png`: where the severity thresholds come from
- [x] Statistical check: `outputs/evaluation/bootstrap_final_vs_baseline.json`

## 5. If the live demo fails
- [ ] Put the screenshots and panels into the slide deck itself (backup slides after the demo slide), so no file switching is needed.
- [ ] Also copy `presentation/` to a USB stick or cloud drive, as PDFs/PNGs that open on any computer.
- [ ] Walk the demo story with the screenshots in the same order as `DEMO_SCRIPT.md`:
  `01_dashboard` → `05_analyze_empty` → `figures/panel_India_005612.jpg` → `gradcam_India_005612_det1/det2` →
  `02_report_13` (cards) → `03_history` → `04_map`.
- [ ] Say it plainly: "The live server isn't cooperating, so here are screenshots from the same
  system with the same image." Don't try to debug in front of the audience.
- [ ] Without internet: everything except the map tiles works locally (the model, API and UI run offline).

## 6. Technical fallbacks (only if you have a minute)
- Model not loading → check that `models/yolo11n_rdd_full640.pt` exists (SHA-256 in `models/FINAL_MODEL.md`).
- Port already in use → `lsof -i :8000` / `lsof -i :5173` and stop the old process, or restart the laptop before the talk.
- Command-line demo without the web app (prints detections, severity and suggestions and writes panels):
  ```bash
  python ml/inference.py --source demo_images/India_005612.jpg
  ```
