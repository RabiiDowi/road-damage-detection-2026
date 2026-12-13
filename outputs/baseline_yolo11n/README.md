# Baseline YOLO11n (512 px) qualitative outputs, archived 10 Dec 2026

These are copies of `outputs/predictions`, `outputs/explanations` and `outputs/samples` exactly as the baseline model `models/yolo11n_rdd.pt` produced them, before the full640 model was promoted. Those folders now hold the deployed model's outputs.

Regenerate them with:

```bash
ROADDAMAGE_CONFIG_DIR=ml/experiments/baseline512 python ml/inference.py --source <images>
```

That command writes into the deployed folders.

Baseline metrics are in `outputs/evaluation/yolo11n_rdd/`.
- backend_storage/: the demo database (12 seeded reports, seed 7) and images exactly as produced by the baseline model.
