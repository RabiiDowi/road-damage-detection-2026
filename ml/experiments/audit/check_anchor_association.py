"""Audit check: does every final detection map to its own raw anchor, and is the match exact?

For all test images and both models: compares the old association rule (independent argmax of
IoU x class prob) with the one-to-one rule now used in YOLOExplainer, and reports the matched IoU
and |anchor probability - reported confidence|.
Usage: python ml/experiments/audit/check_anchor_association.py
"""
import json, sys
from pathlib import Path
import cv2, numpy as np, torch
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "ml"))
from roaddamage.detector import RoadDamageDetector
from roaddamage.explainability import YOLOExplainer, _box_iou

out = {}
files = sorted((REPO / "data/processed/rdd_full640/images/test").glob("*.jpg"))
for name, w, sz in [("final", "models/yolo11n_rdd_full640.pt", 640), ("baseline", "models/yolo11n_rdd.pt", 512)]:
    det = RoadDamageDetector(str(REPO / w)); det.imgsz = sz
    exp = YOLOExplainer(det.model, imgsz=sz)
    n_det = n_img_multi = old_coll = new_coll = 0; ious = []; pdiff = []; overl = 0
    for f in files:
        img = cv2.imread(str(f)); dets, _ = det.predict(img)
        if not dets: continue
        boxes, probs, (r, l, t) = exp.raw_forward(img)
        lb = [exp._det_to_lb(d["bbox"], r, l, t) for d in dets]; cls = [int(d["class_id"]) for d in dets]
        old = [int(torch.argmax(_box_iou(boxes, b) * probs[c])) for b, c in zip(lb, cls)]
        new = exp.match_anchors(boxes, probs, lb, cls)
        n_det += len(dets); n_img_multi += len(dets) > 1
        old_coll += len(old) - len(set(old)); new_coll += len(new) - len(set(new))
        for i, (b, c, d) in enumerate(zip(lb, cls, dets)):
            ious.append(float(_box_iou(boxes[new[i]:new[i] + 1], b)[0])); pdiff.append(abs(float(probs[c, new[i]]) - d["confidence"]))
            for j in range(i + 1, len(dets)):
                if cls[j] == c and float(_box_iou(lb[j][None], b)[0]) >= 0.3: overl += 1
    out[name] = {"detections": n_det, "images_with_2plus_detections": n_img_multi,
                 "same_class_pairs_overlapping_iou_ge_0.3": overl,
                 "anchor_collisions_old_rule": old_coll, "anchor_collisions_one_to_one_rule": new_coll,
                 "matched_iou_min": round(min(ious), 4), "matched_iou_median": round(float(np.median(ious)), 4),
                 "share_matched_iou_ge_0.95": round(float(np.mean(np.array(ious) >= 0.95)), 4),
                 "abs_prob_minus_conf_max": round(max(pdiff), 4), "abs_prob_minus_conf_median": round(float(np.median(pdiff)), 4)}
    print(name, out[name])
p = REPO / "outputs/evaluation/audit"; p.mkdir(parents=True, exist_ok=True)
(p / "anchor_association.json").write_text(json.dumps(out, indent=1))
