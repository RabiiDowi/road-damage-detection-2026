# Cloud GPU training plan (proposal, 10 Dec 2026)

Status: **proposal only.** No data has been downloaded, no training started, the deployed model is
unchanged.

## 1. How much more RDD2022 data exists

Source: Arya et al., *RDD2022* (arXiv 2209.08538), Fig. 4 (images) and Fig. 5 (training labels).
Our locally downloaded Czech and India labels match the paper's per-class counts **exactly**
(e.g. Czech D00 988, D10 399, D20 161, D40 197), so the table is reliable for our label mapping.

| Country | Labelled train images | Camera / view | Resolution | D00 long. | **D10 transverse** | D20 alligator | D40 pothole |
|---|---|---|---|---|---|---|---|
| Czech (used) | 2,829 | smartphone, car | 600×600 | 988 | 399 | 161 | 197 |
| India (used) | 7,706 | smartphone, car | 720×720 | 1,555 | 68 | 2,021 | 3,187 |
| **Japan** | **10,506** | smartphone, car | 600×600 | 4,049 | **3,979** | **6,199** | 2,243 |
| United States | 4,805 | Google Street View | 640×640 | 6,750 | 3,295 | 834 | 135 |
| China MotorBike | 1,977 | smartphone, motorbike | 512×512 | 2,678 | 1,096 | 641 | 235 |
| Norway | 8,161 | high-res camera | **3650×2044** | 8,570 | 1,730 | 468 | 461 |
| China Drone | 2,401 | drone, top-down | 512×512 | 1,426 | 1,263 | 293 | 86 |
| **All** | **38,385** | | | 26,016 | **11,830** | 10,617 | 6,544 |

(The public test images of RDD2022 have no released labels and cannot be used.)

**Transverse cracks:** we currently train on **329** transverse boxes (all that Czech + India can
give without touching val/test). Japan alone adds **3,979** (≈ 12×). Japan + US + China MotorBike
add 8,370 (≈ 25×). This class is the project's weakest and is data-starved, so this is the most
direct lever available.

**Domain fit to our app (dash-cam, forward-facing):**
- **Japan** is the best match: same capture protocol and resolution as Czech, and the same
  originating research group and labelling guide. Include first.
- **US and China MotorBike** are ground-level and forward-facing, but from a different camera and
  platform. Include in a second step, and measure the effect.
- **Norway** (3650×2044 wide images): downscaling to 640 px makes cracks a few pixels wide. It
  needs tiling (e.g. SAHI) and is a separate project. Exclude.
- **China Drone** (top-down view) does not match a dash-cam app. Exclude, or use only as an
  out-of-domain test.

**Download size:** we measured Czech ≈ 257 MB and India ≈ 527 MB. By images per MB, Japan is
roughly 1 GB and US + China MotorBike under 1 GB; Norway dominates the 13 GB archive. These are
estimates. The exact sizes can be read from the archive index (a few kB) when you approve
downloads; our downloader already fetches single countries.

## 2. Will it materially improve detection?

Likely yes for recall and transverse cracks; the size of the gain is uncertain. The evidence:
- Our own data was the binding constraint. YOLO11s (3.6× capacity) gave no gain, while +57% data
  with oversampling gave ΔmAP@50 +0.074 [+0.043, +0.110].
- Validation mAP plateaued, and transverse cracks (329 boxes) remain the weakest class
  (AP 0.28).
- The RDD2020 challenge (Japan + India + Czech) winners reached F1 ≈ 0.67 with YOLOv5 ensembles
  (RDD2022 paper). That is not directly comparable to our F1 0.46 (different test set, ensembles,
  larger models), but it indicates the headroom.

**Risks:**
- Label conventions differ between countries. The Japanese guide separates construction joints
  (D01/D11) from cracks; we must keep mapping only D00/D10/D20/D40.
- Extra data from other countries can dilute the Czech/India domain.

**Honest expectation on our fixed Czech + India test:** roughly +0.03 to +0.10 mAP@50 overall,
and a much larger relative gain for transverse cracks. This is a judgement, not a measurement;
the experiment is what settles it.

**Methodological bonus without training:** once Japan is downloaded, evaluating the *current*
baseline and final models on a Japan hold-out gives a true **cross-country** test, answering
audit point C3. That is inference only.

## 3. Which platform

| Platform | GPU | Cost | Limits | Verdict |
|---|---|---|---|---|
| **Kaggle Notebooks** | T4 ×2 or P100, 16 GB | free | ~30 GPU-h/week (floats with demand), ~9–12 h per session, persistent 20 GB output | **Best for the ablation phase:** free, enough for YOLO11n, resumable from checkpoints |
| **Google Colab Pro** ($10 / 100 compute units) | T4, L4, A100 40/80 GB, G4 | ≈ $0.12/h T4, $0.17 L4, $0.54–0.75 A100 (measured Mar 2026; rates drift) | disconnects; Drive I/O is slow for 20k small files (copy a zip to local disk) | **Best value for the bigger runs:** 100 units ≈ 13–18 A100-hours |
| Paid cloud (RunPod, Vast, Lambda) | RTX 4090 $0.34–0.69/h, L4 ≈ $0.43–0.80/h, A100 80 GB $1.19–2.19/h | per second | none; full control, SSH, stable disk | **Most reliable:** needed for multi-hour YOLO11m / RT-DETR runs, or if Colab disconnects |
| Your M1 | MPS, 8 GB | free | ≈ 14 img/s measured (≈ 25–35× slower than an A100) | Keep for evaluation, XAI and the app |

Prices come from third-party trackers and provider pages (Aug–Oct 2026) and must be re-checked
when booking.

**Reproducibility rule:** do **not** compare cloud-trained runs with the M1-trained ones. Re-train
the baseline and final recipes on the cloud as anchors. Pin `ultralytics==8.4.231`, record the
torch/CUDA versions, and keep the test set byte-identical.

## 4. Memory, time and cost estimates

**Training throughput.** Measured on the M1: 14 img/s. The cloud figures are estimates for
YOLO11n at 640 px, and the first job is a 1-epoch timing run to replace them with measured
numbers:

| GPU | Estimated img/s | Note |
|---|---|---|
| T4 | ~90 | |
| L4 | ~170 | |
| RTX 4090 / A100 | ~350 | data-loader bound; needs ≥ 8 CPU cores |

YOLO11s costs ~2.5× and YOLO11m ~6× the compute of YOLO11n. 768 px costs ×1.44.

**GPU memory at batch 16, 640 px** (Ultralytics AutoBatch can confirm):

| Model | Memory | Fits a 16 GB T4? |
|---|---|---|
| YOLO11n / YOLO26n | ~3 GB | yes |
| YOLO11s | ~5 GB | yes |
| YOLO11m | ~9 GB | yes |
| RT-DETR-l | ~14–18 GB | batch 8 on a T4; better on L4 / A100 |

At 768 px, add ~45%.

| ID | Experiment | Train images/epoch | Epochs | Image-iterations | T4 (Kaggle, free) | A100 / 4090 (paid) |
|---|---|---|---|---|---|---|
| A-grid | Ablation on current data: 6 configs × 3 seeds (§5) | 2.1–4.1k | 25–60 | ≈ 3.6 M total | ≈ 11–13 h → ~½ weekly quota | ≈ 3 h → **≈ $2–6** |
| B1 | + Japan, YOLO11n 640, RFS, 3 seeds | ≈ 14k | 100 | 1.4 M each | ≈ 4.5 h each (fits a session) | ≈ 1.2 h each → ≈ $2–3 each |
| B2 | + Japan + US + China MotorBike, 640 | ≈ 20k | 100 | 2.0 M | ≈ 6–7 h | ≈ 1.7 h → ≈ $2–4 |
| B3 | B2 at **768 px** | ≈ 20k | 100 | ≈ 2.9 M (equivalent) | ≈ 9–10 h (needs a resume) | ≈ 2.5 h → ≈ $3–5 |
| C1 | YOLO11s on the best data | ≈ 20k | 100 | ×2.5 | ≈ 16 h | ≈ 4 h → ≈ $5–9 |
| C2 | YOLO11m on the best data | ≈ 20k | 100 | ×6 | impractical | ≈ 9–10 h → ≈ $12–20 |
| C3 | YOLO26n (NMS-free; P2 variant for small objects) | ≈ 20k | 100 | ≈ ×1.1 | ≈ 7 h | ≈ 2 h → ≈ $2–4 |
| C4 | RT-DETR-l (transformer reference) | ≈ 20k | 72 | ≈ ×8 | impractical | ≈ 10–12 h → ≈ $15–25 |

**Total for A + B + one C run:** roughly $15–40 on paid GPUs, or about one month of Colab Pro
units. A and B1 fit in free Kaggle quota within about 2 weeks.

**640 vs 768 px.** Most source images are 600–720 px, so 768 px *upsamples* them. It can help thin
or small cracks, but it cannot add real detail. Train at 640 by default; run 768 once (B3) as a
measured ablation. Larger sizes only make sense for Norway with tiling. A longer schedule (100
epochs) is justified once the data is ~5× larger.

## 5. Prioritised plan

### Phase A: methodology (do first; cheap; answers the audit)
On the existing Czech + India data, cloud-trained, 3 seeds each, on the identical test set:

| Config | Data | px | Epochs | RFS | Question |
|---|---|---|---|---|---|
| A0 | baseline 2,098 | 512 | 25 | no | anchor (re-run of the baseline) |
| A1 | baseline 2,098 | 512 | 60 | no | effect of the schedule (audit M2) |
| A2 | full 3,301 | 512 | 60 | no | effect of data |
| A3 | full 3,301 | 512 | 60 | yes | effect of oversampling |
| A4 | full 3,301 | 640 | 60 | yes | effect of resolution (= final recipe; anchor) |
| A5 | full 3,301 | 640 | 60 | no | RFS at 640 (cross-check) |

This gives a one-factor-at-a-time chain A0 → A1 → A2 → A3 → A4, with seed error bars. It turns
"the package works" into an attribution, plus measured seed variance (audit C3). It is mainly a
**scientific** contribution; it is not expected to raise accuracy.

### Phase B: performance through data (main accuracy lever)
- **B0 (inference only):** evaluate the current models on a new Japan hold-out. This is the
  cross-country generalisation result.
- **B1:** + Japan, 3 seeds.
- **B2:** + US + China MotorBike.
- **B3:** 768 px.

The test sets are:
- the old Czech + India test, byte-identical (headline continuity);
- new group-split hold-outs per added country, so per-country results can be reported.

The leakage guard (25-frame groups) applies to every country.

**Leave-one-country-out**, B1 vs B1-without-Czech evaluated on the Czech test, is optional but
strong evidence for transfer.

### Phase C: capacity and architecture (only after B fixes the data)
- **YOLO11s vs YOLO11n on the B-data:** with 5× more data, does capacity now help? (It did not on
  3k images.)
- **One genuinely different architecture.** Recommended: **YOLO26n/YOLO26n-p2**, still
  lightweight and NMS-free, with a P2 head for thin cracks. Optionally RT-DETR-l as a
  non-lightweight transformer upper bound.
- **Caveat:** our per-detection HiResCAM expects an NMS (one-to-many) head and refuses end-to-end
  heads. Deploying YOLO26 or RT-DETR would need an XAI adaptation (explaining the one-to-one
  head's query/anchor), which is roughly 1–2 days of work. That is a reason to treat them as
  research comparisons unless they win clearly.

### Recommended order and budget
1. A-grid on Kaggle (free) or a 4090 (≈ $5).
2. Japan download → B0 (inference) → B1.
3. B2/B3 on Colab Pro or an A100 (≈ $10).
4. C1 + C3 (≈ $10).
5. C2/C4 only if time and budget allow.

The final model is promoted only if it beats the current one on the fixed test set, with seed CIs.

## 6. Should Platt calibration go into the app?

**Measured** (`outputs/evaluation/audit/calibration_per_class.json`; fit on val, evaluated on test,
scores ≥ 0.25):

| Class | n test / val | Precision | Mean raw score | Mean Platt | ECE raw → Platt |
|---|---|---|---|---|---|
| Longitudinal | 180 / 204 | 0.57 | 0.43 | 0.56 | 0.143 → **0.037** |
| Transverse | 47 / 41 | 0.53 | 0.40 | 0.51 | 0.166 → 0.081 |
| **Alligator** | 161 / 178 | 0.55 | 0.50 | 0.65 | 0.079 → **0.133 (worse)** |
| Pothole | 164 / 131 | 0.57 | 0.41 | 0.54 | 0.164 → 0.058 |
| All | 552 | 0.56 | — | — | 0.120 [0.086, 0.158] → 0.051 [0.032, 0.093] |

**Assessment.**
- **What it does well:** Platt scaling is monotonic, so it changes no detection, ranking, mAP or
  P/R; only the displayed number changes. It was fitted on val and validated on test, which is
  the correct protocol.
- **Why it is not appropriate yet:**
  1. **Class-agnostic calibration is wrong for alligator cracks:** it makes them over-confident.
     Per-class calibration is needed, but val has only 41 transverse detections, too few for a
     stable per-class fit.
  2. **It is dataset- and model-specific:** "the probability that this box matches a labelled
     defect at IoU ≥ 0.5, on Czech/Indian val data". It must be refitted for any retrained model,
     and Phase B will replace the model and enlarge val.
  3. **Semantics:** if shown, it must be labelled as an estimate of how often such detections are
     correct, not "the probability that damage is present".
  4. **App rules would change meaning:** the "verify manually below 0.40" rule corresponds to a
     Platt value of 0.54. Rules must stay defined on the raw score, or be re-derived explicitly.
- **Recommendation:** do **not** integrate now. Integrate once, for the model that comes out of
  Phase B, with these safeguards:
  - **Fitting:** per-class calibration (or a shared slope with per-class intercepts) fitted on
    the larger multi-country val set, with bootstrap CIs, and validated on test;
  - **Storage:** keep the raw score in the API and database, add `calibrated_score` alongside it,
    and store the calibrator as a model-hash-tagged artifact;
  - **Decisions:** keep all thresholds on the raw score;
  - **Labelling:** show "estimated precision (validation-calibrated)" in the UI.

  Integrating today's global fit would improve the average while knowingly mis-calibrating one
  class.

## Sources
- Arya et al., RDD2022, arXiv 2209.08538 (Figs. 2, 4, 5; Table 2): https://arxiv.org/abs/2209.08538
- Kaggle GPU quota (third-party summaries; check your account): https://gpuperhour.com/blog/free-cloud-gpus-and-credits, https://aiagentskit.com/blog/google-colab-vs-kaggle-notebooks-free-gpu/
- Colab compute-unit rates: https://mccormickml.com/2024/04/23/colab-gpus-features-and-pricing/, https://flaviocopes.com/google-colab
- Paid GPU prices: https://www.runpod.io/gpu-cloud/pricing, https://tech-insider.org/runpod-vs-lambda-vs-vast-ai-2026/, https://www.hostinger.com/tutorials/cloud-gpu-pricing/

## 7. Status update: Kaggle preparation (10 Dec 2026)

**Done:**
- **Japan download:** 10,506 images, which matches the paper.
- **Leakage-safe split:** whole 25-frame groups, seed 42, 70/15/15, backgrounds capped at 10%.

  | Split | Images | Transverse boxes |
  |---|---|---|
  | Train | 6,142 | 2,760 |
  | Val | 1,364 | 642 |
  | Test | 1,271 | 577 |

  The Czech/India val/test lists are byte-identical to the originals. Tests in
  `backend/tests/test_kaggle_pack.py` check this, and that no frame group is shared between
  training and evaluation lists.
- **Kaggle package:** `data/processed/kaggle_upload/rdd_kaggle_pack.zip` (1.04 GB). Setup steps
  are in `ml/kaggle/KAGGLE_SETUP.md`.
- **Evaluator:** the list-based evaluator (`ml/kaggle/eval_lists.py`) reproduces the existing
  `metrics.json` of both models exactly.

**Cross-country baseline** (inference only; `outputs/evaluation/japan_crosscountry/`):

| Model | Czech+India test mAP50 | Japan test mAP50 | Japan F1@0.25 | Japan transverse AP50 |
|---|---|---|---|---|
| Baseline (512) | 0.343 | 0.148 | 0.168 | 0.055 |
| Deployed full640 | 0.417 | 0.124 | 0.169 | 0.087 |

Both models lose more than half their mAP50 on Japanese roads. Japan val agrees (0.153 / 0.118).
The in-domain gain of full640 does **not** transfer: it has lower mAP50 on Japan and a precision
of 0.22 vs 0.43. It does have higher recall, particularly for transverse cracks (0.21 vs 0.10).

These are point estimates. No CI has been computed for the Japan difference between the two
models. Part of the gap may be annotation-convention differences between countries, not only
domain shift.

This is the strongest argument yet for multi-country training (B1): the deployed model should not
be presented as country-independent.

**Not yet done:** the GPU benchmark. It runs on your Kaggle account (`MODE = "bench"`), and the
schedule will be derived from the measured speeds.

## 8. Measured Kaggle benchmark (10 Dec 2026, rdd-auto v1, 2× Tesla T4, 4 CPUs, 33.7 GB RAM)

Raw data: `outputs/kaggle/rdd-auto/latest-20261210-112957/`. Each figure is from one epoch, so it
includes warm-up and slightly understates steady-state speed.

| Recipe | img/s | Epoch (train) | Val (450 img) | GPU memory |
|---|---|---|---|---|
| YOLO11n 512 b16 (A0/A1) | 114 | 18.5 s | 4.2 s | 2.0 GB |
| YOLO11n 640 b8 (A4/A5, M1 batch) | 91 | 45 s | 3.7 s | 1.7 GB |
| YOLO11n 640 b16 (B) | 127 | 32 s | 4.0 s | 3.1 GB |
| + RAM cache | 135 (+6%) | 30 s | 3.8 s | 3.0 GB |
| YOLO11n 768 b16 | 98 | 42 s | 4.9 s | 4.2 GB |
| YOLO11s 640 b16 | 80 | 51 s | 5.1 s | 5.5 GB |
| YOLO26n 640 b16 | 104 | 39 s | 4.1 s | 3.5 GB |
| Two jobs at once (640 b16 on GPU0 while GPU1 trains) | 73 each | — | — | — |

- **Throughput:** the T4 is ≈ 6–9× the M1 (14 img/s). Data loading on 4 CPUs is the limit, so
  the RAM cache helps little.
- **Two concurrent jobs:** give ≈ 1.15× combined throughput at no extra quota. The whole session
  counted as ≈ 0.34 GPU-h for 22 min.
- **CUDA/MPS parity on `test_ci`:** ΔmAP50 −0.0007 (deployed) and +0.0027 (baseline), within the
  0.005 tolerance.
- **Preparation:** cell 3 took 612 s. Images took ≈ 10 s; the 12,980 small label files took
  ≈ 600 s. Fix: ship the labels as one archive.

### Estimated run times (single job; ×1.6–1.7 when two share the machine)
- A0 11 min, A1 26 min
- A4 52 min, A5 43 min
- B1 (+Japan, 80 ep) ≈ 2.5 h; B1u ≈ 2.1 h
- B3 (768) ≈ 3.2 h, C1 (YOLO11s) ≈ 3.8 h, C3 (YOLO26n) ≈ 3.0 h

Add ≈ 10 min of preparation per session until the labels archive is in place, plus ≈ 3 min of
test-set evaluation per run. Estimates are ±20%.

## 9. Session 1 results (10 Dec 2026)
Full report: `outputs/evaluation/kaggle_session1/SESSION1_REPORT.md`.

**Single-seed results with 25-frame-group bootstrap CIs:**

| Comparison | ΔmAP50 on the Czech+India test |
|---|---|
| B1 (+Japan) − deployed | +0.061 [+0.028, +0.091] |
| B1 − A4 | +0.059 [+0.024, +0.089]; transverse AP50 +0.116 [+0.026, +0.189] |
| A4 − A0, package reproduced on the cloud | +0.056 [+0.024, +0.091] |
| A1 − A0, schedule | +0.014, n.s. |
| A4 − A5, RFS | +0.009, n.s. |

On Japan, RFS gives −0.042 [−0.054, −0.030]. B1 reaches 0.541 mAP50 on Japan, but that is
in-domain: Japan is in its training data.

No model has been promoted. The deployed model is unchanged.
