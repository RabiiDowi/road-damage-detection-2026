"""Why did the old bootstrap's full-test mAP@50 (0.3408 / 0.4344) differ from the headline (0.343 / 0.417)?
Re-computes mAP@50 with the old pipeline (model.predict per image, greedy confidence-ordered IoU-0.5
matching, ap_per_class) while changing one convention at a time.
Usage: python ml/experiments/audit/old_bootstrap_discrepancy.py"""
import json, sys
from pathlib import Path
import cv2, numpy as np
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "ml"))
from evaluate import match, load_gt  # noqa: E402
from ultralytics import YOLO  # noqa: E402
from ultralytics.utils.metrics import ap_per_class  # noqa: E402

root = REPO / "data/processed/rdd_full640"; files = sorted((root / "images/test").glob("*.jpg"))
out = {}
for name, w, sz, headline in [("baseline", "models/yolo11n_rdd.pt", 512, 0.343), ("final", "models/yolo11n_rdd_full640.pt", 640, 0.4167)]:
    m = YOLO(str(REPO / w)); res = {"headline_ultralytics_val": headline}
    for label, iou in (("old_pipeline_nms0.5", 0.5), ("old_pipeline_nms0.6", 0.6)):
        tp, cf, pc, gt = [], [], [], []
        for f in files:
            img = cv2.imread(str(f)); h, wd = img.shape[:2]
            r = m.predict(img, conf=0.001, iou=iou, imgsz=sz, device="mps", verbose=False, max_det=300)[0]
            n = len(r.boxes)
            pb = r.boxes.xyxy.cpu().numpy() if n else np.zeros((0, 4)); c = r.boxes.cls.cpu().numpy().astype(int) if n else np.zeros(0, int)
            s = r.boxes.conf.cpu().numpy() if n else np.zeros(0)
            gb, gc = load_gt(root / "labels/test" / f"{f.stem}.txt", wd, h)
            t, _ = match(pb, c, s, gb, gc); tp.append(t); cf.append(s); pc.append(c); gt.append(gc)
        res[label] = round(float(ap_per_class(np.concatenate(tp)[:, None], np.concatenate(cf), np.concatenate(pc), np.concatenate(gt))[5][:, 0].mean()), 4)
    out[name] = res; print(name, res)
(REPO / "outputs/evaluation/audit/old_bootstrap_discrepancy.json").write_text(json.dumps(out, indent=1))
