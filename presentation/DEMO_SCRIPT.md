# Live demo script (≈ 3 minutes)

Safe path: **one upload of a known image** that gives a clear, rich result, then show the stored
history, map and report. Everything below was rehearsed on 10 Dec 2026 with the deployed final
model (`yolo11n_rdd_full640.pt`); the expected outputs are the real outputs for this image. Both
detections are correct (true positives against the ground truth).

---

## Before the presentation (10 minutes before)

1. Connect to the internet (map tiles come from OpenStreetMap) and plug in the laptop.
2. Terminal 1, backend (from the project folder):
   ```bash
   source .venv/bin/activate && uvicorn app.main:app --app-dir backend --port 8000
   ```
   Wait for `Application startup complete` (the model loads and warms up in a few seconds).
3. Terminal 2, frontend:
   ```bash
   cd frontend && npm run dev
   ```
4. Open **http://localhost:5173** in the browser. The page must **not** show a "Model not loaded"
   warning banner. Optional check: http://localhost:8000/health should show `"model_loaded": true`.
5. **Warm up the map:** open the Map page once, click **High** so the Delhi tiles load, then go back to the Dashboard.
6. Keep `demo_images/India_005612.jpg` easy to find (Finder favourites or Desktop).
7. Browser zoom ~110–125% so the audience can read it; close other tabs and notifications.
8. Have `presentation/screenshots/` open in a separate window as the fallback.

---

## Step 1: Dashboard (20 s)
**Open:** http://localhost:5173 (Dashboard).

**Point out:** total reports, detections by damage type, severity distribution, the number of
low-confidence detections flagged for verification, and recent reports.

**Say:** "This is the overview a maintenance team would see. These reports were created by
running real test images through the system. Their locations are illustrative, because the dataset
has no GPS. Let me analyse a new image."

## Step 2: Upload and analyse (30 s)
**Click:** **Analyze** in the top bar → click the upload area → choose `demo_images/India_005612.jpg`.
**Type** latitude `28.6139` and longitude `77.2090` (central Delhi, illustrative).
**Click:** **Analyze Road**. The result appears in about a second.

**Say:** "I upload a dash-cam image from the Indian part of the test set, which the model never saw in
training. I add a location. In a real deployment this would come from the vehicle's GPS, or from
**Use Current Location**."

> Don't use **Use Current Location** live: the browser permission prompt can stall the demo.

## Step 3: Detection result (30 s)
**Point out** the summary card:
* **Alligator Crack, 74% confidence, severity High, priority Urgent**
* "2 detections · overall High Urgent"
* the model name `yolo11n_rdd_full640.pt` and the timings (~75 ms detection, ~200 ms explanation)

**Say:** "The model found two defects: a large area of alligator, or fatigue, cracking across the
lane, and a small pothole. The card shows the most severe one. 74% is a high confidence for this
model; on the test set, detections above 70% were correct about 95% of the time."

## Step 4: Grad-CAM explanation (40 s)
**Show** the "Visual comparison": Original | Detection | Explanation side by side.
**Click** **#1 Alligator Crack** under "Explain:" → the heatmap concentrates on the cracked patch
in the middle of the lane.
**Click** **#2 Pothole** → the heatmap moves to the small pothole.

**Say:** "This is our per-detection Grad-CAM. Each box gets its own heatmap, computed from the
gradients of *that* detection's score. The large box covers the whole lane, but the evidence sits on
the cracked patch; for the pothole it sits on the pothole. We tested this quantitatively: greying out
just 1% of the image where the heatmap points almost always removes the detection, while 1% of
random pixels almost never does. The honest caveat is that this mainly shows it points at the right
*region*."

## Step 5: Severity and recommendation (40 s)
**Scroll** to the detection cards.

**Point out on #1 (alligator crack):** "Severity basis: area_ratio = 0.473 (share of road area);
thresholds Low < 0.14 ≤ Medium < 0.32 ≤ High → **High**", heatmap in box 94%, suggested action
"Full-depth repair or resurfacing; structural inspection recommended" (**Urgent**).

**Point out on #2 (pothole):** area_ratio 0.009 < 0.013 → **Low**, 54% confidence (no
verification flag; that appears only below 40%), heatmap in box 93%, action "Monitor and schedule
minor patching" (**Routine**).

**Say:** "Severity is rule-based and transparent. The thresholds are the median and 85th percentile
of real defect sizes in the dataset, and the system shows the exact numbers. Low-confidence
detections aren't hidden; they're flagged for a human to verify. The action is a *suggestion* from
a rule table, not an engineering diagnosis, as the disclaimer says. A single photo can't measure
depth, and perspective makes near defects look bigger; those are stated limitations."

## Step 6: History (15 s)
**Click:** **History**. The new report is the top row (High / Urgent, Delhi coordinates).

**Say:** "Every analysis is stored in SQLite: one report with its detections. You can filter by
severity or damage type."

## Step 7: Map (25 s)
**Click:** **Map** → click the **High** filter → the map zooms to the High-severity reports in Delhi.
**Click** the red marker of the new report → the popup shows the type, severity, confidence, time and a thumbnail.

**Say:** "Reports with coordinates appear on OpenStreetMap, coloured by worst severity: red, orange,
green, grey for no damage. A road authority could use this to prioritise repairs geographically."

> If the popup you open belongs to another report, try the neighbouring red marker. There are
> three other High reports in Delhi (#1, #6, #7). The new upload becomes report #13.

## Step 8: Open the saved report (20 s)
**Click:** "Open report #… →" in the popup → the full report page: images, per-detection
heatmaps, severity basis, suggestions, disclaimer and a small location map.

**Say:** "This is the stored report, exactly as analysed, so it can be reviewed later or printed for a maintenance crew. That's the full loop: image, detection, explanation, severity, suggestion, location, map."

---

## If something goes wrong
| Problem | What to do |
|---|---|
| "Model not loaded" banner / analysis returns 503 | Say "the system refuses to invent results when the model is missing" and switch to the screenshots |
| Backend or frontend won't start | Present `presentation/screenshots/01–05` (`02_report_13.png` is exactly this demo's result) and `presentation/figures/panel_India_005612.jpg` |
| Map tiles are grey (no internet) | Markers and popups still work; say tiles need internet, then show `screenshots/04_map.png` |
| Upload dialog is hard to find on screen | Drag `India_005612.jpg` from Finder onto the upload area |
| Analysis is slow the first time | It's the first request after start-up; wait 2–3 s (the model is warmed up at start-up, so this is rare) |

## After the demo (optional)
To remove the demo report: open it and click **Delete** (asks for confirmation).

## Optional second image (if there is time or a question about transverse cracks)
`demo_images/Czech_002041.jpg` (coordinates `50.0755`, `14.4378`, Prague) gives three correct detections:
- Longitudinal Crack 75% (Medium)
- Longitudinal Crack 49% (High)
- **Transverse Crack 41%** (Medium)

It shows the class the baseline almost never found (2 of 73 on the test set; the final model finds 25 of 73).
