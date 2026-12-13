"""SUPERSEDED (10 Dec 2026): use ml/experiments/audit/bootstrap_exact.py.
This script's matching rule (greedy, confidence-ordered) does not reproduce the headline Ultralytics mAP
(full-test point values 0.3408 / 0.4344 instead of 0.343 / 0.417), so its +0.091 is not an interval around
the reported +0.074. Kept unchanged so the earlier result file can be reproduced. See docs/AUDIT_RESPONSE.md §2.2.
"""
"""Paired bootstrap (over test images) of baseline vs full640: mAP@50 (IoU-0.5 greedy matching, conf>=0.001)
and P/R/F1 at the deployment threshold 0.25. Each model runs at its own training resolution.
Usage: python ml/experiments/full640/bootstrap_compare.py"""
import json, sys
from pathlib import Path
import numpy as np, cv2
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "ml"))
from evaluate import match, load_gt
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class

MODELS = {"baseline": (REPO / "models/yolo11n_rdd.pt", 512),
          "full640": (REPO / "outputs/experiments/full640/models/yolo11n_rdd_full640.pt", 640)}
TEST = REPO / "data/processed/rdd_subset"
files = sorted((TEST / "images/test").glob("*.jpg"))
per = {}
for name, (w, sz) in MODELS.items():
    m = YOLO(str(w)); recs = []
    for f in files:
        img = cv2.imread(str(f)); h, wd = img.shape[:2]
        r = m.predict(img, conf=0.001, iou=0.5, imgsz=sz, device="mps", verbose=False, max_det=300)[0]
        n = len(r.boxes)
        pb = r.boxes.xyxy.cpu().numpy() if n else np.zeros((0, 4)); pc = r.boxes.cls.cpu().numpy().astype(int) if n else np.zeros(0, int)
        pf = r.boxes.conf.cpu().numpy() if n else np.zeros(0)
        gb, gc = load_gt(TEST / "labels/test" / f"{f.stem}.txt", wd, h)
        tp, _ = match(pb, pc, pf, gb, gc)                        # for AP (all detections)
        k = pf >= 0.25
        tp25, used25 = match(pb[k], pc[k], pf[k], gb, gc)          # deployment operating point
        recs.append(dict(tp=tp, conf=pf, cls=pc, gt=gc, tp25=int(tp25.sum()), fp25=int((~tp25).sum()), fn25=int((~used25).sum()),
                         tp25_c=np.bincount(pc[k][tp25], minlength=4), gt_c=np.bincount(gc, minlength=4)))
    per[name] = recs

def stats(recs, idx):
    tp = np.concatenate([recs[i]["tp"] for i in idx]); conf = np.concatenate([recs[i]["conf"] for i in idx])
    cls = np.concatenate([recs[i]["cls"] for i in idx]); gt = np.concatenate([recs[i]["gt"] for i in idx])
    ap = ap_per_class(tp[:, None], conf, cls, gt)[5][:, 0].mean() if len(gt) else 0.0
    T = sum(recs[i]["tp25"] for i in idx); F = sum(recs[i]["fp25"] for i in idx); N = sum(recs[i]["fn25"] for i in idx)
    P = T / (T + F) if T + F else 0; R = T / (T + N) if T + N else 0; F1 = 2 * P * R / (P + R) if P + R else 0
    trv = sum(recs[i]["tp25_c"][1] for i in idx) / max(1, sum(recs[i]["gt_c"][1] for i in idx))
    return dict(mAP50=ap, P=P, R=R, F1=F1, transverse_R=trv)

allidx = np.arange(len(files))
point = {n: stats(r, allidx) for n, r in per.items()}
rng = np.random.default_rng(42); B = 1000
diffs = {k: [] for k in point["baseline"]}
for _ in range(B):
    idx = rng.integers(0, len(files), len(files))
    a, b = stats(per["baseline"], idx), stats(per["full640"], idx)
    for k in diffs: diffs[k].append(b[k] - a[k])
out = {"note": "paired bootstrap over 452 test images, 1000 resamples, seed 42; mAP50 from greedy IoU-0.5 matching (close to, not identical to, Ultralytics val)",
       "point": {n: {k: round(float(v), 4) for k, v in s.items()} for n, s in point.items()},
       "diff_full640_minus_baseline": {k: {"mean": round(float(np.mean(v)), 4), "ci95": [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)],
                                           "p_le_0": round(float(np.mean(np.array(v) <= 0)), 4)} for k, v in diffs.items()}}
p = REPO / "outputs/experiments/full640/evaluation/bootstrap_vs_baseline.json"
p.write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
