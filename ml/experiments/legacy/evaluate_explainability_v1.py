"""LEGACY v1 deletion test, kept only to document how the original XAI numbers were produced.

KNOWN BUG (found 10 Dec 2026 during the audit): delete_topk() thresholds with np.quantile(hm, 1 - frac)
and deletes hm >= thr. Grad-CAM/HiResCAM maps are ~95% exact zeros, so thr == 0 and the WHOLE image
is greyed out. The v1 Grad-CAM "100% disappearance" result is therefore an artifact. Use
ml/evaluate_explainability.py (v2) instead. Do not use the numbers from this script.
"""
# (original docstring follows)
"""Quantitative sanity check of the explanation heatmaps (deletion test).

Heatmaps are only useful if they point at evidence the model actually uses.
For each detection on test images we:
  1. compute a heatmap with each method (Grad-CAM, EigenCAM, and a random
     smooth map as a control);
  2. replace the top-k% most "important" pixels with the dataset grey value (114);
  3. re-run the detector and record the confidence of the best-matching
     detection of the same class (IoU >= 0.3; 0 if it disappears).
A *faithful* explanation should cause a larger confidence drop than the
random control. We also report the "pointing game" style metric: the share
of heatmap mass that falls inside the detection box.

This tests model-faithfulness, not whether the model is *right*.

Usage:
    python ml/evaluate_explainability.py --weights models/yolo11n_rdd.pt --images 40 --topk 0.1
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from roaddamage.config import load_config, resolve_path  # noqa: E402
from roaddamage.detector import RoadDamageDetector  # noqa: E402
from roaddamage.explainability import YOLOExplainer  # noqa: E402
from evaluate import iou_matrix  # noqa: E402


def random_map(shape, rng) -> np.ndarray:
    h, w = shape[:2]
    small = rng.random((max(2, h // 32), max(2, w // 32))).astype(np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def delete_topk(img: np.ndarray, hm: np.ndarray, frac: float) -> np.ndarray:
    thr = np.quantile(hm, 1 - frac)
    out = img.copy()
    out[hm >= thr] = 114
    return out


def score_after(det: RoadDamageDetector, img: np.ndarray, d: dict) -> float:
    dets, _ = det.predict(img, conf=0.01)
    same = [x for x in dets if x["class_id"] == d["class_id"]]
    if not same:
        return 0.0
    ious = iou_matrix(np.array([d["bbox"]]), np.array([x["bbox"] for x in same]))[0]
    cands = [x["confidence"] for x, i in zip(same, ious) if i >= 0.3]
    return max(cands) if cands else 0.0


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default=cfg["model"]["default_weights"])
    ap.add_argument("--images", type=int, default=40)
    ap.add_argument("--topk", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    det = RoadDamageDetector(args.weights)
    exp = YOLOExplainer(det.model, imgsz=det.imgsz, method="gradcam")
    rng = np.random.default_rng(args.seed)
    files = sorted((resolve_path(cfg["paths"]["processed_data"]) / "images" / "test").glob("*.jpg"))
    rows = []
    used = 0
    for f in files:
        if used >= args.images:
            break
        img = cv2.imread(str(f))
        dets, _ = det.predict(img)
        if not dets:
            continue
        used += 1
        gcams = exp.gradcam(img, dets)
        ecam = exp.eigencam(img)
        for d, g in zip(dets, gcams):
            row = {"image": f.name, "class": d["class_name"], "conf": d["confidence"]}
            for name, hm in (("gradcam", g.heatmap), ("eigencam", ecam), ("random", random_map(img.shape, rng))):
                after = score_after(det, delete_topk(img, hm, args.topk), d)
                row[f"{name}_drop"] = d["confidence"] - after
                x1, y1, x2, y2 = (int(v) for v in d["bbox"])
                row[f"{name}_in_box"] = float(hm[y1:y2, x1:x2].sum() / (hm.sum() + 1e-9))
            rows.append(row)
    if not rows:
        raise SystemExit("No detections found on test images.")

    import pandas as pd

    df = pd.DataFrame(rows)
    summary = {"images": used, "detections": len(df), "topk_fraction": args.topk,
               "mean_confidence_drop": {m: round(float(df[f"{m}_drop"].mean()), 4)
                                        for m in ("gradcam", "eigencam", "random")},
               "share_of_heatmap_in_box": {m: round(float(df[f"{m}_in_box"].mean()), 4)
                                           for m in ("gradcam", "eigencam", "random")},
               "gradcam_beats_random_fraction": round(float((df["gradcam_drop"] > df["random_drop"]).mean()), 4)}
    out = resolve_path(cfg["paths"]["evaluation_dir"]) / Path(args.weights).stem
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "xai_deletion_test.csv", index=False)
    (out / "xai_faithfulness.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
