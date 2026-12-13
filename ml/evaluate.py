"""Evaluate a trained detector on the held-out test split.

Produces, in outputs/evaluation/<run>/ :
  metrics.json          overall + per-class P, R, mAP@50, mAP@50:95, latency, size
  per_class.csv         per-class table
  operating_point.csv   TP / FP / FN counts at the deployment confidence threshold
  confusion_matrix*.png, PR/F1 curves (from Ultralytics)
  examples/{tp,fp,fn}/  example images for qualitative error analysis
                        (green = ground truth, blue = true positive,
                         red = false positive, yellow = missed ground truth)

Usage:
    python ml/evaluate.py --weights models/yolo11n_rdd.pt
    python ml/evaluate.py --weights models/yolo11s_rdd.pt --split val
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from roaddamage.config import load_config, resolve_device, resolve_path  # noqa: E402
from roaddamage.visualization import pretty  # noqa: E402

GT_C, TP_C, FP_C, FN_C = (60, 200, 60), (230, 130, 20), (40, 40, 230), (0, 215, 255)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def load_gt(label_path: Path, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    rows = [list(map(float, ln.split())) for ln in label_path.read_text().splitlines() if ln.strip()] \
        if label_path.exists() else []
    if not rows:
        return np.zeros((0, 4)), np.zeros(0, int)
    r = np.array(rows)
    cx, cy, bw, bh = r[:, 1] * w, r[:, 2] * h, r[:, 3] * w, r[:, 4] * h
    return np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1), r[:, 0].astype(int)


def match(pred_boxes, pred_cls, pred_conf, gt_boxes, gt_cls, thr=0.5):
    """Greedy class-aware matching (highest confidence first). Returns tp_mask, matched_gt_mask."""
    tp = np.zeros(len(pred_boxes), bool)
    used = np.zeros(len(gt_boxes), bool)
    ious = iou_matrix(pred_boxes, gt_boxes)
    for i in np.argsort(-pred_conf):
        cand = [(ious[i, j], j) for j in range(len(gt_boxes)) if not used[j] and gt_cls[j] == pred_cls[i]]
        if cand:
            best_iou, j = max(cand)
            if best_iou >= thr:
                tp[i], used[j] = True, True
    return tp, used


def draw(img, boxes, color, labels, thick=2):
    for b, t in zip(boxes, labels):
        x1, y1, x2, y2 = map(int, b)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)
        cv2.putText(img, t, (x1 + 2, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)


def benchmark(model, files, imgsz, device, n=50, warmup=5):
    imgs = [cv2.imread(str(f)) for f in files[: n + warmup]]
    for im in imgs[:warmup]:
        model.predict(im, imgsz=imgsz, device=device, verbose=False)
    times = []
    for im in imgs[warmup:]:
        t0 = time.perf_counter()
        model.predict(im, imgsz=imgsz, device=device, verbose=False)
        times.append((time.perf_counter() - t0) * 1000)
    return {"mean_ms": round(statistics.mean(times), 2), "median_ms": round(statistics.median(times), 2),
            "p95_ms": round(float(np.percentile(times, 95)), 2), "fps": round(1000 / statistics.mean(times), 1),
            "n_images": len(times)}


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default=cfg["model"]["default_weights"])
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--conf", type=float, default=cfg["inference"]["conf_threshold"],
                    help="deployment threshold used for the operating point and examples")
    ap.add_argument("--examples", type=int, default=12, help="examples to save per category")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    from ultralytics import YOLO

    weights = resolve_path(args.weights)
    if not weights.exists():
        raise SystemExit(f"Weights not found: {weights}")
    run = weights.stem
    out = resolve_path(cfg["paths"]["evaluation_dir"]) / run
    out.mkdir(parents=True, exist_ok=True)
    data_yaml = resolve_path(cfg["paths"]["processed_data"]) / "data.yaml"
    data = yaml.safe_load(data_yaml.read_text())
    names = {int(k): v for k, v in data["names"].items()}
    imgsz = cfg["inference"]["imgsz"]
    device = resolve_device(args.device)

    model = YOLO(str(weights))
    # ---- 1. Standard COCO-style detection metrics (Ultralytics validator) ----
    val = model.val(data=str(data_yaml), split=args.split, imgsz=imgsz, batch=8, conf=0.001, iou=0.6,
                    device=device, plots=True, project=str(out.parent), name=f"{run}_val_{args.split}",
                    exist_ok=True, verbose=False)
    box = val.box
    per_class = []
    for i, c in enumerate(val.ap_class_index):
        p, r, ap50, ap = box.class_result(i)
        per_class.append({"class": names[int(c)], "precision": round(float(p), 4), "recall": round(float(r), 4),
                          "mAP50": round(float(ap50), 4), "mAP50_95": round(float(ap), 4),
                          "instances": int(val.nt_per_class[int(c)]) if hasattr(val, "nt_per_class") else None})
    val_dir = Path(val.save_dir)
    for f in val_dir.glob("*.png"):
        shutil.copy2(f, out / f.name)

    # ---- 2. Operating point at the deployment threshold + qualitative examples ----
    img_dir = resolve_path(cfg["paths"]["processed_data"]) / "images" / args.split
    lbl_dir = resolve_path(cfg["paths"]["processed_data"]) / "labels" / args.split
    files = sorted(img_dir.glob("*.jpg"))
    counts = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    ex_dir = {k: out / "examples" / k for k in ("tp", "fp", "fn")}
    for d in ex_dir.values():
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
    saved = {k: 0 for k in ex_dir}
    for f in files:
        img = cv2.imread(str(f))
        h, w = img.shape[:2]
        res = model.predict(img, conf=args.conf, iou=cfg["inference"]["iou_threshold"], imgsz=imgsz,
                            device=device, verbose=False)[0]
        pb = res.boxes.xyxy.cpu().numpy() if len(res.boxes) else np.zeros((0, 4))
        pc = res.boxes.cls.cpu().numpy().astype(int) if len(res.boxes) else np.zeros(0, int)
        pf = res.boxes.conf.cpu().numpy() if len(res.boxes) else np.zeros(0)
        gb, gc = load_gt(lbl_dir / f"{f.stem}.txt", w, h)
        tp, used = match(pb, pc, pf, gb, gc)
        for i in range(len(pb)):
            counts[names[pc[i]]]["tp" if tp[i] else "fp"] += 1
        for j in range(len(gb)):
            if not used[j]:
                counts[names[gc[j]]]["fn"] += 1
        for kind, cond in (("tp", tp.any()), ("fp", (~tp).any()), ("fn", (~used).any())):
            if cond and saved[kind] < args.examples:
                vis = img.copy()
                draw(vis, gb, GT_C, [f"GT {pretty(names[c])}" for c in gc])
                draw(vis, pb[tp], TP_C, [f"TP {pretty(names[c])} {s:.2f}" for c, s in zip(pc[tp], pf[tp])])
                draw(vis, pb[~tp], FP_C, [f"FP {pretty(names[c])} {s:.2f}" for c, s in zip(pc[~tp], pf[~tp])])
                draw(vis, gb[~used], FN_C, [f"MISSED {pretty(names[c])}" for c in gc[~used]], 3)
                cv2.imwrite(str(ex_dir[kind] / f.name), vis)
                saved[kind] += 1

    op_rows = []
    for c in names.values():
        k = counts[c]
        p = k["tp"] / (k["tp"] + k["fp"]) if k["tp"] + k["fp"] else 0.0
        r = k["tp"] / (k["tp"] + k["fn"]) if k["tp"] + k["fn"] else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        op_rows.append({"class": c, **k, "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)})
    T = {k: sum(r[k] for r in op_rows) for k in ("tp", "fp", "fn")}
    P = T["tp"] / (T["tp"] + T["fp"]) if T["tp"] + T["fp"] else 0.0
    R = T["tp"] / (T["tp"] + T["fn"]) if T["tp"] + T["fn"] else 0.0
    op_rows.append({"class": "all", **T, "precision": round(P, 4), "recall": round(R, 4),
                    "f1": round(2 * P * R / (P + R), 4) if P + R else 0.0})

    # ---- 3. Speed and size ----
    lat_dev = benchmark(model, files, imgsz, device)
    lat_cpu = benchmark(model, files, imgsz, "cpu", n=30) if device != "cpu" else lat_dev
    n_params = sum(p.numel() for p in model.model.parameters())

    metrics = {
        "run": run, "weights": str(weights), "split": args.split, "n_images": len(files),
        "overall": {"precision": round(float(box.mp), 4), "recall": round(float(box.mr), 4),
                    "mAP50": round(float(box.map50), 4), "mAP50_95": round(float(box.map), 4)},
        "per_class": per_class,
        "operating_point": {"conf_threshold": args.conf, "iou_match": 0.5, "rows": op_rows},
        "latency": {"device": device, device: lat_dev, "cpu": lat_cpu,
                    "note": "end-to-end model.predict() incl. pre/post-processing, batch size 1"},
        "model": {"size_mb": round(weights.stat().st_size / 1e6, 2), "parameters_m": round(n_params / 1e6, 2)},
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    with open(out / "per_class.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(per_class[0].keys()))
        wr.writeheader(); wr.writerows(per_class)
    with open(out / "operating_point.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(op_rows[0].keys()))
        wr.writeheader(); wr.writerows(op_rows)

    print(json.dumps({k: metrics[k] for k in ("overall", "latency", "model")}, indent=2))
    print("\nPer class:")
    for r in per_class:
        print(f"  {r['class']:20s} P={r['precision']:.3f} R={r['recall']:.3f} "
              f"mAP50={r['mAP50']:.3f} mAP50-95={r['mAP50_95']:.3f}")
    print(f"\nResults written to {out}")


if __name__ == "__main__":
    main()
