# Experiment `full640`: more data + 640 px + longer schedule + repeat-factor sampling

**Status: prepared, NOT trained.** The deployed baseline stays exactly as it is:
- `models/yolo11n_rdd.pt`, SHA-256 `6683a696…f90c84f`
- `ml/configs/config.yaml`
- `data/processed/rdd_subset`
- `outputs/evaluation/`

Nothing in this experiment writes to any of those.

## What changes vs. the baseline

| | Baseline `yolo11n_rdd` | `full640` |
|---|---|---|
| Model / init | YOLO11n, COCO-pretrained | same |
| Classes | 4 (longitudinal, transverse, alligator, pothole) | same |
| Test set | 452 images (`rdd_subset/images/test`) | **byte-identical copy** |
| Val set (early stopping) | 450 images | **byte-identical copy** |
| Train images | 2,098 (1,876 positive + 222 background) | **3,301** (2,971 positive + 330 background) |
| Train instances | 3,644 | **5,929** (+63 %) |
| Class imbalance | none (only the subset's inverse-frequency selection) | **repeat-factor sampling**, t = 0.5 → 4,093 samples/epoch; transverse instances seen per epoch 329 → 838 |
| Image size | 512 | **640** (≈ native: India 720 px, Czech 600 px) |
| Batch | 16 (nominal batch 64 via gradient accumulation) | **8** (same nominal batch 64) |
| Epochs / patience | 25 / 10 | **60 / 15** |
| Optimizer / LR | auto → AdamW, lr0 0.00125, cosine | same (auto picks AdamW below 10k iterations: ~3.9k here) |
| Augmentation, seed, AMP, close_mosaic | Ultralytics defaults, 42, off, 5 | same |
| Deployment threshold for evaluation | conf 0.25, NMS IoU 0.5 | same |

**Leakage guard:** RDD images are numbered in capture order. Every image in the same group of 25 consecutive frames as a baseline val or test image is excluded from training (2,400 images), so neighbouring frames of the same road cannot leak into the test.

## Commands (run from the repository root, with `.venv` active)

```bash
export ROADDAMAGE_CONFIG_DIR=ml/experiments/full640
# 0. (done) build data/processed/rdd_full640
python ml/prepare_experiment_dataset.py
# 1. smoke test (done 9 Dec 2026: 72 s train + 15 s val, MPS 2.2-2.3 GB, no errors)
python ml/train.py --model yolo11n --name smoke_full640 --epochs 1 --fraction 0.25
# 2. full run (~4–6.5 h); keep the Mac awake and on power
caffeinate -is python ml/train.py --model yolo11n --name yolo11n_rdd_full640 > outputs/experiments/full640/train.log 2>&1
#    if interrupted: caffeinate -is python ml/train.py --model yolo11n --name yolo11n_rdd_full640 --resume
# 3. evaluate on the SAME test set at the same operating point
python ml/evaluate.py --weights outputs/experiments/full640/models/yolo11n_rdd_full640.pt
python ml/experiments/full640/conf_analysis.py outputs/experiments/full640/models/yolo11n_rdd_full640.pt
```

All outputs (runs, weights, evaluation, predictions) go to `outputs/experiments/full640/`.

## Interpreting the result

- This is a single run with one seed. Differences of about ±0.02 mAP@50 are within run-to-run noise (YOLO11n vs YOLO11s differed by 0.016).
- Four things change at once, so a gain shows that the package works but cannot be split between the individual changes. The cheapest follow-up ablation would be the same run with `--rfs-threshold 0`, to isolate the effect of oversampling on transverse cracks.

## Outcome (after the Dec 2026 audit)

- Test mAP@50 0.343 → 0.417: Δ +0.074, 95% CI [+0.043, +0.110]. This is an exact-convention paired
  bootstrap over 25-frame groups (`outputs/evaluation/audit/bootstrap_exact.json`).
- `bootstrap_compare.py` in this folder is superseded: its matching rule did not reproduce the
  headline mAP. See `docs/AUDIT_RESPONSE.md`, which also ranks the proposed follow-up ablations.
