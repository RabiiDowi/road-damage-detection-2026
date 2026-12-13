"""Confidence-range analysis at the deployment threshold (conf/iou/imgsz from the active config).
Usage: [ROADDAMAGE_CONFIG_DIR=...] python ml/experiments/full640/conf_analysis.py [weights]"""
import sys, json
from pathlib import Path
import numpy as np, cv2, yaml
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "ml"))
from evaluate import match, load_gt
from roaddamage.config import load_config, resolve_path, resolve_device
from ultralytics import YOLO

cfg = load_config(); ic = cfg["inference"]
w = resolve_path(sys.argv[1] if len(sys.argv) > 1 else cfg["model"]["default_weights"])
data = resolve_path(cfg["paths"]["processed_data"])
names = {int(k): v for k, v in yaml.safe_load((data / "data.yaml").read_text())["names"].items()}
model = YOLO(str(w)); dev = resolve_device("auto")
rows = []  # conf, cls, tp
dep_rows = 0
for f in sorted((data / "images/test").glob("*.jpg")):
    img = cv2.imread(str(f)); h, wd = img.shape[:2]
    r = model.predict(img, conf=ic["conf_threshold"], iou=ic["iou_threshold"], imgsz=ic["imgsz"], device=dev, verbose=False)[0]
    n = len(r.boxes)
    pb = r.boxes.xyxy.cpu().numpy() if n else np.zeros((0, 4))
    pc = r.boxes.cls.cpu().numpy().astype(int) if n else np.zeros(0, int)
    pf = r.boxes.conf.cpu().numpy() if n else np.zeros(0)
    gb, gc = load_gt(data / "labels/test" / f"{f.stem}.txt", wd, h)
    tp, _ = match(pb, pc, pf, gb, gc)
    dep_rows += min(n, ic["max_detections"])
    rows += [(float(c), names[int(k)], bool(t)) for c, k, t in zip(pf, pc, tp)]
conf = np.array([r[0] for r in rows]); tpm = np.array([r[2] for r in rows]); cls = np.array([r[1] for r in rows])
out = {"weights": str(w), "conf_threshold": ic["conf_threshold"], "n_det": len(rows), "n_det_with_max_det_50": dep_rows,
       "tp": int(tpm.sum()), "fp": int((~tpm).sum()),
       "overall": {k: round(float(v), 4) for k, v in dict(mean=conf.mean(), median=np.median(conf), min=conf.min(), max=conf.max(),
                   p25=np.percentile(conf, 25), p75=np.percentile(conf, 75)).items()}}
edges = [(0.25, .40, "25-39%"), (.40, .50, "40-49%"), (.50, .60, "50-59%"), (.60, .70, "60-69%"), (.70, .80, "70-79%"), (.80, .90, "80-89%"), (.90, 1.0001, "90-100%")]
out["bins"] = []
for lo, hi, lab in edges:
    m = (conf >= lo) & (conf < hi); n = int(m.sum()); t = int(tpm[m].sum())
    out["bins"].append({"range": lab, "n": n, "tp": t, "fp": n - t, "precision": round(t / n, 4) if n else None})
out["per_class"] = []
for c in names.values():
    m = cls == c
    out["per_class"].append({"class": c, "n": int(m.sum()), "tp": int(tpm[m].sum()),
        "mean": round(float(conf[m].mean()), 4) if m.any() else None, "median": round(float(np.median(conf[m])), 4) if m.any() else None,
        "min": round(float(conf[m].min()), 4) if m.any() else None, "max": round(float(conf[m].max()), 4) if m.any() else None})
out["tp_conf"] = {"mean": round(float(conf[tpm].mean()), 4), "median": round(float(np.median(conf[tpm])), 4)}
out["fp_conf"] = {"mean": round(float(conf[~tpm].mean()), 4), "median": round(float(np.median(conf[~tpm])), 4)}
print(json.dumps(out, indent=1))
