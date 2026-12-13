| Metric (test split, 452 images / 795 boxes) | Baseline YOLO11n (512 px, 25 ep) | YOLO11s (512 px, 25 ep) | Final YOLO11n (full640, deployed) |
|---|---|---|---|
| Parameters | 2.61 M | 9.43 M | 2.61 M |
| File size | 5.49 MB | 19.16 MB | 5.51 MB |
| mAP@50 | 0.3430 | 0.3275 | 0.4167 |
| mAP@50:95 | 0.1330 | 0.1196 | 0.1598 |
| Precision (best-F1 point) | 0.4033 | 0.3369 | 0.5020 |
| Recall (best-F1 point) | 0.3767 | 0.4040 | 0.4145 |
| P / R / F1 at conf 0.25 | 0.56 / 0.27 / 0.36 | 0.59 / 0.25 / 0.35 | 0.56 / 0.39 / 0.46 |
| Latency M1 GPU (MPS) | 11.51 ms | 22.29 ms | 16.01 ms |
| Latency M1 CPU | 41.05 ms | 80.35 ms | 54.52 ms |
| Image size / epochs | 512 px / 25 | 512 px / 25 | 640 px / 60 |
| Training time (M1) | 57 min | 95 min | 289 min |
| mAP@50 longitudinal crack | 0.3892 | 0.3540 | 0.4501 |
| mAP@50 transverse crack | 0.1774 | 0.1628 | 0.2792 |
| mAP@50 alligator crack | 0.4931 | 0.4478 | 0.5225 |
| mAP@50 pothole | 0.3122 | 0.3452 | 0.4149 |
| Recall@0.25 longitudinal crack | 0.27 (71/267) | 0.25 (68/267) | 0.39 (103/267) |
| Recall@0.25 transverse crack | 0.03 (2/73) | 0.04 (3/73) | 0.34 (25/73) |
| Recall@0.25 alligator crack | 0.45 (79/174) | 0.40 (69/174) | 0.51 (88/174) |
| Recall@0.25 pothole | 0.22 (61/281) | 0.21 (60/281) | 0.33 (94/281) |
