# Deadline roadmap (hard deadline 13 Dec 2026; 14 Dec = buffer only)

Written 10 Dec 2026, 17:30, while Session 2 runs. Estimates use the measured T4 benchmark and
Session 1's real run times. Each estimate is ±25%. Kaggle queue waits of 0–60 min come on top.

## Budget

**Free Kaggle quota:**
- Used: 4.13 GPU-h.
- After Session 2: ≈ 20 GPU-h left until the reset, which is 12 Dec 00:00 UTC (02:00 local).
  The reset brings 30 GPU-h.

**Measured costs:**
- One T4 x2 session counts once, however many runs it holds. Two runs in parallel cost the same
  quota as one.
- Paired runs are ≈ 1.7× slower each.
- B1 (YOLO11n, 640, 9.4k images, RFS) took 162 s/epoch paired. It early-stopped at epoch 67
  (best epoch 47) after 3.0 h.

**Wall-clock is the real constraint.** About three more paired sessions fit before 12 Dec midday:
Session 2 (tonight), Session 3 (11 Dec daytime) and Session 4 (11 Dec night).

## Candidate experiments, ranked

The "expected gain" column is a judgement from the literature and our own Session 1 data. It is
not a measurement.

| Rank | Experiment | Expected gain (CI test) | GPU-h (paired session) | Complexity | XAI compatible | Dependencies |
|---|---|---|---|---|---|---|
| 1 | **B2: + US training data** (YOLO11n, 640). The China motorbike data is held out as the unseen country. | **Medium–high.** US training adds 4,668 longitudinal and 2,236 transverse boxes (Japan+CI train has 3,089 transverse). The Japan effect was +0.06 mAP50, so +0.02–0.05 is plausible; uncertain. | ≈ 4 | Low: same pipeline, new lists, one new small dataset upload | ✅ | Done: splits built, upload ≈ 0.5 GB |
| 2 | **C1: YOLO11s on the B2 data** | **Medium.** It gave nothing on 3k images, but capacity usually pays with 3–4× more data. +0.02–0.04 plausible. Inference ≈ 2.5× slower; still fine on CPU. | ≈ 6 | Low | ✅ (same head) | B2 lists |
| 3 | **RFS decision**: B1u vs B1 (already in Session 2) | Settles whether the final model uses RFS: better Japan precision vs better transverse recall | 0 extra | — | ✅ | Session 2 |
| 4 | **768 px** (YOLO11n, best data) | **Low–medium.** Sources are 600–720 px, so 768 mostly upsamples; it may help thin cracks. +0–0.02 | ≈ 4.5 | Low | ✅ | B2 |
| 5 | **Extra seed of the winner** | No accuracy gain, but needed for rigour: the final model gets n ≥ 2 | ≈ 3–4 | Low | ✅ | Winner known |
| 6 | **YOLO26n** (NMS-free) | Unknown, ± | ≈ 3.5 | Medium | ❌: the end-to-end head breaks per-detection HiResCAM. 1–2 days to adapt, so it does not fit the deadline. | — |
| 7 | **Small-crack specialisation** (P2 head, or SAHI tiled inference) | Possibly helps thin cracks. The P2 head has no pretrained weights; SAHI multiplies inference cost. | 4–6 | High | P2 ❌ (needs XAI change); SAHI ⚠ | — |

**Not recommended before the deadline:**
- YOLO26n and P2/SAHI. They risk the deadline and the explainability pipeline. Both belong under
  Future work.
- More A-series seeds. These are marginal methodological comparisons; Session 2 already gives B1
  three seeds plus a matched control.

## Geographic generalisation (no leakage)

- **China MotorBike is reserved entirely as an unseen-country test set.** All of its images go to
  `test_unseen_cm`, and none is ever used for training, validation or threshold/calibration
  fitting. This tests the model on new roads, a new country and a new camera platform.
- **US is split** with the same 25-frame grouping (70/15/15, seed 42) into train / val / `test_us`.
- **Unchanged:** `test_ci` (452 images) and `test_japan` (1,271 images) stay byte-identical. All
  existing lists and datasets are kept.
- **First result is free:** every existing model (A0–A6, B1, B1u) will be evaluated on
  `test_unseen_cm` by inference only, before any further training.


### Expansion built (10 Dec, 17:45): `data/processed/kaggle_expansion/` → private Kaggle dataset `rdd-expansion`

**United States**, 4,805 images, split into 25-frame groups (70/15/15, seed 42):

| Split | Images | Longitudinal | Transverse | Alligator | Pothole |
|---|---|---|---|---|---|
| train | 3,350 | 4,668 | 2,236 | 601 | 87 |
| val | 730 | 1,057 | 540 | 124 | 30 |
| test (`test_us`) | 725 | 1,025 | 519 | 109 | 18 |

**China MotorBike, unseen:** all 1,977 images (43 backgrounds) form `test_unseen_cm`, with boxes
long. 2,678 / transv. 1,096 / allig. 641 / pothole 235.

**B2 training set:** `b2_train_unique` = Japan+CI train + US train = 12,793 images. The RFS version
has 16,002 lines; class factors: long. 1.04, transv. 1.37, allig. 1.11, pothole 1.70.

**Checkpoint selection:** `val_b2` = `val_ci_japan` + `val_us` = 2,544 images.

**Leakage tests:** `backend/tests/test_kaggle_pack.py`, 12 pass. They check:
- no US frame group appears in two splits;
- China MotorBike is absent from every training and validation list;
- `test_ci`, `test_japan` and `test_us` are disjoint from training.

## Schedule

| When | GPU (Kaggle) | Local work (Mac) |
|---|---|---|
| **10 Dec evening → night** | **Session 2** (submitted 17:16): B1 seeds 1–2, B1u, A6 control; ≈ 6 h | US/China MotorBike download and splits; upload the expansion dataset; extend the analysis (confidence, ECE, reliability, seed SD); draft the report |
| **11 Dec morning** | — | Analyse Session 2: seed mean ± SD, B1 vs A6, B1 vs B1u. Evaluate all models on China MotorBike (unseen). **Decision: approve Session 3.** |
| **11 Dec ≈ 09:00–16:00** | **Session 3**: B2 (YOLO11n + US) and C1 (YOLO11s + US) in parallel; ≈ 6 h | Report writing (methods, Session 1/2 results) |
| **11 Dec ≈ 17:00 → night** | **Session 4** (approval needed): second seed of the best B2/C1 variant, paired with either the 768 px version or the runner-up's seed; ≈ 6 h, spanning the quota reset | Analyse Session 3; prepare the final-model pipeline |
| **12 Dec** | No training (emergency re-run only) | Select the final model **on validation**. Thresholds on val; global and per-class calibration on val; final test evaluation on `test_ci`, `test_japan`, `test_us`, `test_unseen_cm`; XAI v2 re-run; severity/recommendation checks; integrate into the app; all tests |
| **13 Dec** | — | Finish the report, figures, tables, limitations and references; verify the app |
| 14 Dec | — | Buffer only |

**Quota check:** Session 2 ≈ 6 h + Session 3 ≈ 6 h ≈ 12 h, under the ≈ 25.9 h left before the
reset. Session 4 runs across the reset.

## Realistic view of the targets

The targets are mAP50 55–65%, mAP50-95 25–30%, P ≥ 70%, R 55–65% and transverse AP50 ≥ 50%. B1
currently scores 48.0 / 18.9 / 61 / 40 / 37.5 on `test_ci`.

- **mAP50 55%+ on Czech+India** would need about +0.07 on top of B1. That is possible only if
  more data and YOLO11s add up well. My honest central expectation is **≈ 0.50–0.54**.
- **P ≥ 70% and R ≥ 55% at the same time** is unlikely for these classes. Even strong RDD2022
  systems (multi-model ensembles) reach F1 ≈ 0.67–0.70. One threshold can buy precision, but only
  at the cost of recall. Thresholds will be chosen on val and reported with the full P–R trade-off,
  not tuned to hit a number.
- **Transverse AP50 ≥ 50%** is plausible on Japan, where B1 already scores 46%, and harder on
  Czech+India, where only 73 test boxes exist and the CI is wide.

## Confidence scores

Low raw scores are partly a property of YOLO11's training. Its task-aligned assigner trains the
class score to track box quality (IoU), so correct detections typically score 0.4–0.6.

**Plan:**
- Report the raw score distributions for every candidate: TP/FP mean and median, per class, the
  share of TPs at ≥ 0.5/0.6/0.7/0.8, and ECE with reliability diagrams.
- Fit calibration on validation only: global Platt, plus per-class Platt or isotonic where the
  validation counts allow. Evaluate it on test.
- If calibration is used in the app, show it as "estimated precision", with the raw score kept
  alongside.
- No score inflation, and no threshold raised just to hide weak predictions.

## Update 11 Dec, 01:10: Session 2 done
Report: `outputs/evaluation/kaggle_session2/SESSION2_REPORT.md`.

**Results:**
- **B1 3-seed mean ± SD on CI:** 0.470 ± 0.009 mAP50, 0.185 ± 0.005 mAP50-95, transverse AP50
  0.357 ± 0.014.
- **B1 − A6 (matched-recipe control):** +0.069 CI, +0.265 on unseen US, +0.196 on unseen China
  MotorBike.
- **RFS kept:** it adds +0.03 on CI and is neutral or slightly positive elsewhere.

**Proposed Session 3** (awaiting approval), on 2× T4:
- `B2_us640_rfs:0` (YOLO11n + US) runs in parallel with `C1_us640_11s_rfs:0` (YOLO11s + US).
- `B2_us640_rfs:1` follows on the first free GPU.
- **Budget:** 10.5 h, within the 19.17 h left before the reset. Runs not finished by then pause with
  checkpoints.
- **Estimated wall-clock:** B2 ≈ 4.5–5 h, C1 ≈ 7–8 h, B2 seed 1 ≈ 5 h (it starts after B2 and may
  pause near the budget).
- **Starting now (≈ 01:15)** puts results at ≈ 11:00–12:00 on 11 Dec and leaves room for Session 4
  on 11 Dec, before the 12 Dec selection day.
- **Evaluation:** once US is in training, `test_us` becomes in-domain. **`test_unseen_cm` is the
  only unseen-country test from then on.**

## Session 3 submitted: 11 Dec, 01:14
**Queue:** `B2_us640_rfs:0` and `C1_us640_11s_rfs:0` run in parallel; `B2_us640_rfs:1` takes the
first GPU that frees up. Budget 10.5 h. RFS kept.
- Both B2 and C1 train on `b2_train_rfs` (16,002 lines), select checkpoints on `val_b2`, and use
  640 px, batch 16, 80 epochs, patience 20.
- The watcher downloads the results automatically, then runs:
  1. selection on the common validation set `val_b2`;
  2. test analysis with B = 2000.

## Pre-registered Session 4 decision rule (written 01:20, before any Session 3 result)
This follows the user's advance authorisation of 11 Dec.

**Model selection** uses only the common validation benchmark `val_b2` (CI + Japan + US val):
- Primary: mAP50.
- Tie-breakers, applied in order if the gap is < 0.005: mAP50-95, then transverse AP50, then F1.
- **Never used:** China MotorBike, and any test set.
- **Bias note:** B2 and C1 select checkpoints on `val_b2` itself, while B1 selected on
  `val_ci_japan`. This slightly favours B2/C1 on `val_b2`. It will be stated in the report.

**Session 4 configuration** (2× T4, budget ≤ 8 h):

| Validation outcome | Session 4 queue |
|---|---|
| C1 (YOLO11s) beats B2 by ≥ 0.010 val mAP50 | `C1_us640_11s_rfs:1` (second seed of the winner) in parallel with `B3_us768_rfs:0` (YOLO11n at 768) |
| Otherwise (B2 wins or the gap < 0.010) | `B2_us640_rfs:2` (third B2 seed) in parallel with `B3_us768_rfs:0` |

The cheaper model is preferred when gains are marginal: inference speed matters, and XAI is
identical for both.

**Do not launch; investigate first** if Session 3 shows:
- any failed, NaN or diverged run;
- B2 *below* B1 on val by more than 0.01;
- a download or analysis error;
- less than 8 h of quota left.

**Timing:** if the user does not respond within 30 minutes of the Session 3 summary, Session 4
launches automatically. Expected: Session 3 ends ≈ 11:45; summary ≈ 13:00; launch ≈ 13:30; done
≈ 21:30 on 11 Dec. 12 Dec stays free for calibration, thresholds, XAI, integration and tests.

**Quota:** after Session 3 (≤ 10.5 h), about 8.7 h are left before the reset on 12 Dec at 02:00
local. Session 4's 8 h budget fits.

**No session beyond Session 4 without explicit approval.**

## Session 3 outcome and Session 4 launch (11 Dec, 10:30)

**Session 3:** all runs complete, early-stopped normally.

| Run | Epochs | val_b2 mAP50 (local MPS) |
|---|---|---|
| B2 s0 | 72 | 0.593 |
| B2 s1 | 72 | 0.592 |
| C1 s0 | 58 | 0.606 |

**Selection rule check:** C1 − B2 s0 on val_b2 = +0.014, paired-bootstrap 95% CI [+0.003, +0.024]. This meets the ≥ 0.010 rule, so the C1 branch is selected. China MotorBike was not used.

**Session 4:** launched 10:30 with queue `C1_us640_11s_rfs:1` and `B3_us768_rfs:0`.
- Budget: 8 h on free T4s; quota before launch was 11.76 h.
- The user approved it explicitly at 10:30.
- **It is the final training session. Session 5 will not be launched.**

## Session 4 outcome and final selection (11 Dec, 17:15)

**Runs:** both complete. C1 s1 stopped at 63 epochs and B3 at 75; quota left 6.05 h.

**Final model: `C1_us640_11s_rfs_s1` (YOLO11s 640)**, selected on val_b2 only:

| Model | val_b2 mAP50 |
|---|---|
| C1 s1 | 0.613 |
| C1 s0 | 0.606 |
| B3 | 0.604 |
| B2 | 0.593 |

- YOLO11s 2-seed mean: 0.610.
- Details in `outputs/evaluation/kaggle_session4/SESSION4_REPORT.md`.
- **No further training.** The 12 Dec tasks are calibration and thresholds (val only), test evaluation, XAI, integration and tests.
