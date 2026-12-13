> **Superseded (Dec 2026).** This folder belongs to the earlier YOLO11n version of the project and is kept only as a record. The final presentation, script, Q&A, report PDF and audit summary are in `submission/`.

# Presentation pack

Updated on 10 Dec 2026 for the deployed final model, **YOLO11n "full640"** (test mAP@50 0.417,
recall 0.39 at conf 0.25). The baseline YOLO11n (0.343 / 0.27) is the documented comparison point.

| File | Use it for |
|---|---|
| [FINAL_PROJECT_SUMMARY.md](FINAL_PROJECT_SUMMARY.md) | Complete written summary: objective → limitations (source for the report and slides) |
| [SLIDE_OUTLINE.md](SLIDE_OUTLINE.md) | 16 slides: bullets, figure, what to say, timing |
| [QA_SHEET.md](QA_SHEET.md) | Likely professor questions with concise, correct answers |
| [DEMO_SCRIPT.md](DEMO_SCRIPT.md) | Step-by-step 3-minute live demo (`demo_images/India_005612.jpg`) |
| [BACKUP_DEMO_CHECKLIST.md](BACKUP_DEMO_CHECKLIST.md) | What to show if the live demo fails |
| [final_results_table.md](final_results_table.md) | Baseline YOLO11n vs YOLO11s vs final YOLO11n (test split) |
| `figures/` | Slide figures (all generated from the project's real results); `figures/baseline/` has the baseline-era set |
| `screenshots/` | Screenshots of the working web app with the final model; `screenshots/baseline/` has the earlier set |
| `../demo_images/` | Images used in the demo (RDD2022 test split, CC BY 4.0) |

Regenerate the figures from existing results (no retraining): `python ml/make_presentation_figures.py`.
