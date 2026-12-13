"""Evaluate weights on a split list (works on Kaggle CUDA and locally on MPS/CPU, no project imports).

Two conventions, identical to ml/evaluate.py:
  * Ultralytics validator: conf 0.001, NMS IoU 0.6 -> P, R, mAP50, mAP50-95 (overall + per class)
  * Operating point: predict at conf 0.25, NMS IoU 0.5, greedy confidence-ordered class-aware IoU>=0.5 matching

Usage: python eval_lists.py --weights W --pool POOL --list LIST.txt --imgsz 640 --out out.json [--device 0]
"""
from __future__ import annotations

import argparse
import json
import tempfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

NAMES = ["longitudinal_crack", "transverse_crack", "alligator_crack", "pothole"]


# --- copied verbatim from ml/evaluate.py (equivalence is unit-tested locally) ---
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
# --- end copy ---


def write_list(pool: Path, names: list[str], dst: Path) -> Path:
    dst.write_text("\n".join(str(pool / "images" / n) for n in names) + "\n")
    return dst


def evaluate(weights: str, pool: Path, list_file: Path, imgsz: int, device, workdir: Path | None = None,
             conf: float = 0.25, nms_iou: float = 0.5) -> dict:
    from ultralytics import YOLO

    names = [ln.strip() for ln in Path(list_file).read_text().splitlines() if ln.strip()]
    assert len(names) == len(set(names)), "evaluation lists must not contain repeats"
    workdir = Path(workdir or tempfile.mkdtemp())
    workdir.mkdir(parents=True, exist_ok=True)
    lst = write_list(pool, names, workdir / f"{Path(list_file).stem}_abs.txt")
    yml = workdir / f"{Path(list_file).stem}.yaml"
    yml.write_text(yaml.safe_dump({"path": str(workdir), "train": str(lst), "val": str(lst),
                                   "names": dict(enumerate(NAMES))}, sort_keys=False))
    model = YOLO(str(weights))
    v = model.val(data=str(yml), split="val", imgsz=imgsz, batch=8, conf=0.001, iou=0.6, device=device,
                  plots=False, verbose=False, project=str(workdir), name="val", exist_ok=True)
    b = v.box
    per_class = {}
    for i, c in enumerate(v.ap_class_index):
        p, r, ap50, ap = b.class_result(i)
        per_class[NAMES[int(c)]] = {"precision": round(float(p), 4), "recall": round(float(r), 4),
                                    "mAP50": round(float(ap50), 4), "mAP50_95": round(float(ap), 4),
                                    "instances": int(v.nt_per_class[int(c)])}
    counts = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    for n in names:
        img = cv2.imread(str(pool / "images" / n)); h, w = img.shape[:2]
        res = model.predict(img, conf=conf, iou=nms_iou, imgsz=imgsz, device=device, verbose=False)[0]
        bx = res.boxes
        pb = bx.xyxy.cpu().numpy() if len(bx) else np.zeros((0, 4))
        pc = bx.cls.cpu().numpy().astype(int) if len(bx) else np.zeros(0, int)
        pf = bx.conf.cpu().numpy() if len(bx) else np.zeros(0)
        gb, gc = load_gt(pool / "labels" / f"{Path(n).stem}.txt", w, h)
        tp, used = match(pb, pc, pf, gb, gc)
        for i in range(len(pb)):
            counts[NAMES[pc[i]]]["tp" if tp[i] else "fp"] += 1
        for j in range(len(gb)):
            if not used[j]:
                counts[NAMES[gc[j]]]["fn"] += 1

    def prf(k):
        p = k["tp"] / (k["tp"] + k["fp"]) if k["tp"] + k["fp"] else 0.0
        r = k["tp"] / (k["tp"] + k["fn"]) if k["tp"] + k["fn"] else 0.0
        return {**k, "precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0}
    op = {c: prf(counts[c]) for c in NAMES}
    op["all"] = prf({k: sum(counts[c][k] for c in NAMES) for k in ("tp", "fp", "fn")})
    return {"weights": str(weights), "list": Path(list_file).stem, "n_images": len(names), "imgsz": imgsz,
            "overall": {"precision": round(float(b.mp), 4), "recall": round(float(b.mr), 4),
                        "mAP50": round(float(b.map50), 4), "mAP50_95": round(float(b.map), 4)},
            "per_class": per_class, "operating_point": {"conf": conf, "nms_iou": nms_iou, "iou_match": 0.5, **op}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True); ap.add_argument("--pool", required=True, type=Path)
    ap.add_argument("--list", required=True, type=Path); ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None); ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    r = evaluate(a.weights, a.pool, a.list, a.imgsz, a.device, a.out.parent / "work")
    a.out.parent.mkdir(parents=True, exist_ok=True); a.out.write_text(json.dumps(r, indent=1))
    print(json.dumps({k: r[k] for k in ("list", "n_images", "overall")}), r["operating_point"]["all"])
