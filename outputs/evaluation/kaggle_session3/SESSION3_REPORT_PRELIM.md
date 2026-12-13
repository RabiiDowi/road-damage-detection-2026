# Session 3 — preliminary report (11 Dec, 10:30)

**Status:** all three runs finished on Kaggle; weights, logs and curves are saved in
`outputs/kaggle/rdd-auto/latest-20261211-101850/`.

**Not yet available:** the full local analysis is still running. It adds:
- the `val_b2` selection table;
- bootstrap confidence intervals;
- raw TP/FP confidence;
- ECE and reliability diagrams.

That analysis will produce `SESSION3_REPORT.md`.

**Sources:**
- Test numbers below come from evaluation on Kaggle's CUDA GPUs. The CUDA results match the local MPS results to within about ±0.003 mAP50.
- B1's US and China MotorBike numbers come from the local Session 2 analysis, because B1 never saw those test lists on Kaggle.

## Runs

| Run | Model | Data | Epochs (early stop) | Best val_b2 mAP50 / mAP50-95 | GPU time |
|---|---|---|---|---|---|
| B2 s0 | YOLO11n | Czech+India+Japan+US, RFS | 72 (best 52) | 0.582 / 0.291 | 4.3 h |
| B2 s1 | YOLO11n | same | 72 (best 52) | 0.582 / 0.293 | 3.0 h |
| C1 s0 | YOLO11s | same | 58 (best 38) | **0.603 / 0.301** | 4.6 h |

Quota left: 11.76 h. It resets 12 Dec, 02:00 local.

## Held-out test results

The operating point for P/R/F1 is conf 0.25, NMS 0.5, IoU match 0.5.

| Test set | Metric | B1 (3 seeds, mean ± SD) | B2 (2 seeds, mean) | C1 (1 seed) |
|---|---|---|---|---|
| Czech+India | mAP50 | 0.470 ± 0.009 | 0.491 | 0.496 |
| | mAP50-95 | 0.185 ± 0.005 | 0.194 | 0.197 |
| | P / R / F1 | 0.60 / 0.41 / 0.49 | 0.64 / 0.41 / 0.50 | 0.63 / 0.43 / 0.51 |
| | Transverse AP50 | 0.357 ± 0.014 | 0.377 (0.418 / 0.336) | 0.389 |
| Japan | mAP50 | 0.542 ± 0.003 | 0.549 | **0.571** |
| | mAP50-95 | 0.249 | 0.260 | 0.271 |
| | F1 | 0.55 | 0.55 | 0.57 |
| | Transverse AP50 | 0.466 | 0.464 | 0.473 |
| US (now in-domain) | mAP50 | 0.447 ± 0.010 | 0.596 | **0.637** |
| | mAP50-95 | – | 0.339 | 0.379 |
| | P / R / F1 | – | 0.64 / 0.71 / 0.68 | 0.64 / 0.74 / 0.69 |
| | Transverse AP50 | 0.504 | 0.645 | 0.652 |
| China MotorBike (unseen, reporting only) | mAP50 | 0.215 ± 0.015 | 0.251 | 0.291 |
| | Recall | – | 0.19 | 0.22 |

## Findings so far

1. **Adding US data was clearly worthwhile.**
   - US test mAP50 rose from 0.447 to 0.60–0.64.
   - Czech+India and Japan did not get worse; both improved slightly.
   - China MotorBike also improved slightly.
2. **YOLO11s (C1) beats YOLO11n (B2).**
   - Validation: about +0.021 mAP50 (0.603 vs 0.582).
   - Tests: higher on Japan, US and China MotorBike, and level on Czech+India.
   - This is still a single C1 seed, so a second seed is needed.
3. **B2's two seeds agree on validation but differ on Czech+India.**
   - Test mAP50: 0.499 vs 0.483.
   - Transverse AP50: 0.418 vs 0.336.
   - Czech+India per-class results are therefore noisy (only 73 transverse instances), so single-seed claims should not be made.
4. **Against the targets** (mAP50 0.55–0.65, mAP50-95 0.25–0.30, P ≥ 0.70, R 0.55–0.65, transverse ≥ 0.50):
   - Met on US and Japan for mAP50 and mAP50-95. US transverse is 0.65.
   - Not met on Czech+India (0.50).
   - Precision at conf 0.25 is about 0.63–0.65, below 0.70.
   - Recall is 0.41–0.51 outside the US.
   - Threshold choice and calibration on 12 Dec, using validation data only, will set the final operating point. Thresholds will not be raised just to hide weak predictions.
5. **No unexpected problems.**
   - All runs completed and early-stopped normally.
   - No divergence and no failed downloads.

## Session 4 recommendation (pre-registered rule)

C1 beats B2 by about 0.021 on val_b2 mAP50, which is at least the 0.010 threshold, so the rule selects:
- **`C1_us640_11s_rfs:1`**, a second YOLO11s seed, to establish C1's seed variability;
- **`B3_us768_rfs:0`**, YOLO11n at 768 px, to test whether higher resolution helps small cracks.

Budget: ≤ 8 h of free T4 quota (11.76 h available). The two runs go in parallel on the two GPUs and should take about 5–6 h.

**Launch:** automatic 30 minutes after this summary unless you reply, subject to one check: the final val_b2 selection numbers from the local analysis must confirm the gap. China MotorBike results are not used for this decision.
