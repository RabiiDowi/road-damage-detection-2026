# Testing

## Automated tests

```bash
.venv/bin/python -m pytest            # from the repository root (config in pyproject.toml)
```

| File | What it covers |
|---|---|
| `backend/tests/test_severity_recommendation.py` (29 tests) | severity thresholds and boundaries, area vs length metric, default rule, cluster escalation, confidence → verification flag (never changes severity), invalid config rejected, shipped config valid; a rule exists for every class × severity, pothole High is urgent, crack Low is sealing, unknown class → fallback, overall priority |
| `backend/tests/test_api.py` (15 tests) | `/health` with and without a model, the backend serves the deployed model configured in `config.yaml` (`models/yolo11n_rdd_full640.pt`), **database creation** (tables + foreign key), 503 when the model is missing (no fake predictions), **invalid file handling** (text file, corrupted JPEG, empty file, too-small image, missing field), coordinate validation, 404s, empty statistics; **with the real trained model**: upload → analyze → images served → **report retrieval** (by id, list, filter) → statistics → delete (DB cascade + files removed); grey image → 0 detections |

Tests that need the trained model (`models/yolo11n_rdd_full640.pt`) or the prepared dataset are
**skipped automatically** if those are missing. Each test app uses its own temporary SQLite
database and storage folder.

Last run (9 Dec 2026): **43 passed**.

## ML pipeline checks

| Check | Command | Expected |
|---|---|---|
| Dataset integrity | `python ml/verify_dataset.py` | "Dataset OK", exit code 0 |
| Inference smoke test | `python ml/inference.py --source outputs/samples/inputs` | JSON + images in `outputs/predictions`, `outputs/explanations` |
| Missing-model handling | `python ml/inference.py --source x.jpg --weights nope.pt` | `ERROR: Model weights not found ...`, exit code 2 |
| XAI faithfulness | `python ml/evaluate_explainability.py` (v2, ~25 min) | Grad-CAM score drop > global random and EigenCAM; reported vs the box-matched random control |
| Audit checks | `python ml/experiments/audit/bootstrap_exact.py` | the `check` block reproduces metrics.json exactly |

## Manual testing checklist (web app)

Start the backend and frontend (see README), then:

**Dashboard**
- [ ] Stats cards show counts. Bars for damage type and severity render. "Recent reports" thumbnails open the report.
- [ ] With the backend stopped, a red "Cannot reach the backend" error appears (no crash).

**Analyze**
- [ ] Click or drag an image; a preview appears; "Remove" clears it.
- [ ] Choosing a non-image file shows "Please choose an image file".
- [ ] Entering only latitude disables "Analyze Road" and shows "Enter both latitude and longitude".
- [ ] Latitude 123 shows a range error.
- [ ] "Use Current Location" asks for browser permission and fills both fields (or shows an error if denied).
- [ ] "Analyze Road" shows a spinner, then: damage type, confidence %, severity badge, suggested maintenance action.
- [ ] Original / Detection / Explanation are shown side by side. The segment buttons show each one large.
- [ ] With several detections, chips switch the explanation to one detection's own heatmap.
- [ ] Detection cards show bbox, severity basis text, "verify manually" for low confidence, and the priority badge.
- [ ] The disclaimer is visible. An image without damage shows "No road damage detected" plus the caveat.

**Map**
- [ ] Reports with coordinates appear as markers coloured by severity; the map zooms to fit them.
- [ ] Popup shows thumbnail, damage type, severity, confidence, timestamp and "Open report" link.
- [ ] Severity filter buttons hide/show markers. The legend is visible. No seams between tiles.

**History / Report**
- [ ] Table lists reports with thumbnails; severity and damage-type filters work; pagination appears after 20.
- [ ] "Delete" asks for confirmation and removes the row; the report page then returns 404.
- [ ] Report page shows the same comparison view and a small location map.
- [ ] Print produces a clean page without navigation.

**Model missing**
- [ ] Start the backend with `MODEL_PATH=models/missing.pt`. `/health` shows `model_loaded: false`, the
      UI shows the yellow "Model not loaded" banner, and analysis returns a clear 503 message.

**Responsive**
- [ ] At phone width (375 px) the navigation wraps, cards stack, and the history table scrolls horizontally.
