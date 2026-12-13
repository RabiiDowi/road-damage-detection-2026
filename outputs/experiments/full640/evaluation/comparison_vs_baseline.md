# full640 vs. deployed baseline: same 452-image test set (10 Dec 2026)

The baseline is unchanged and still deployed. Sources:
- `outputs/evaluation/yolo11n_rdd/metrics.json` (baseline)
- `outputs/experiments/full640/evaluation/yolo11n_rdd_full640/metrics.json`
- `conf_analysis_full640.json`
- `bootstrap_vs_baseline.json`

| Metric | Baseline (512) | full640 (640) | Δ |
|---|---|---|---|
| mAP@50 | 0.343 | **0.417** | +0.074 |
| mAP@50:95 | 0.133 | **0.160** | +0.027 |
| Precision @0.25 | 0.559 | 0.562 | +0.003 |
| Recall @0.25 | 0.268 | **0.390** | +0.122 |
| F1 @0.25 | 0.362 | **0.460** | +0.098 |
| TP / FP / FN @0.25 | 213 / 168 / 582 | 310 / 242 / 485 | |
| Transverse recall @0.25 | 0.027 (2/73) | **0.342 (25/73)** | +0.315 |
| Transverse mAP@50 | 0.177 | 0.279 | +0.102 |
| Latency, MPS | 11.5 ms | 15.6 ms | 1.35× |
| Latency, CPU | 41.1 ms | 58.0 ms | 1.41× |
| Weights | 5.5 MB | 5.5 MB | same |
| Training time | 57 min | 289 min | 5× |

**Is it beyond noise?** A paired bootstrap over the 452 test images (1,000 resamples) gives these 95% confidence intervals for full640 minus baseline:

| Metric | Difference | 95% CI |
|---|---|---|
| mAP@50 | +0.091 | [+0.058, +0.127] |
| Recall | +0.121 | [+0.093, +0.150] |
| F1 | +0.097 | [+0.064, +0.128] |
| Transverse recall | +0.315 | [+0.213, +0.422] |
| Precision | +0.002 | [−0.046, +0.050] |

The bootstrap mAP uses greedy IoU-0.5 matching, so its point values (0.341 vs 0.434) differ slightly from Ultralytics' (0.343 vs 0.417).

Precision is unchanged, so the whole gain is recall. The bootstrap covers test-set sampling, not training-seed variance, which was not measured. Even the lower confidence bound for mAP@50 is about 3× the 0.016 gap between YOLO11n and YOLO11s.

**Resolution check:** the full640 weights run at 512 px still reach mAP@50 0.406 and mAP@50:95 0.154. So most of the gain comes from training (more data, longer schedule, oversampling), not from inference resolution.
