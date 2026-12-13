"""Per-class check of the class-agnostic Platt calibration (fit on val, scores >= 0.25), evaluated on test.
Also a bootstrap CI (over test images) for the test ECE before/after. Inference only; nothing deployed.
Usage: python ml/experiments/audit/calibration_per_class.py"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from threshold_calibration import run, NAMES, REPO  # noqa: E402
from evaluate import match  # noqa: E402
from roaddamage.config import load_config  # noqa: E402
from ultralytics import YOLO  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

cfg = load_config(); root = REPO / cfg["paths"]["processed_data"]
m = YOLO(str(REPO / cfg["model"]["default_weights"]))
def lab(d):
    rows = []
    for i, (pb, pc, pf, gb, gc) in enumerate(d["items"]):
        t, _ = match(pb, pc, pf, gb, gc)
        rows += [(i, s, c, float(y)) for s, c, y in zip(pf, pc, t)]
    a = np.array(rows); return a[a[:, 1] >= 0.25]
V = lab(run(m, root, "val", cfg["inference"]["imgsz"], cfg["inference"]["iou_threshold"]))
T = lab(run(m, root, "test", cfg["inference"]["imgsz"], cfg["inference"]["iou_threshold"]))
lg = lambda p: np.log(p / (1 - p))  # noqa: E731
pl = LogisticRegression(C=1e6).fit(lg(V[:, 1])[:, None], V[:, 3])
cal = lambda s: pl.predict_proba(lg(s)[:, None])[:, 1]  # noqa: E731
def ece(p, y, bins=np.linspace(0, 1, 11)):
    e = 0.0
    for a, b in zip(bins[:-1], bins[1:]):
        k = (p >= a) & (p < b) if b < 1 else (p >= a)
        if k.any(): e += k.mean() * abs(p[k].mean() - y[k].mean())
    return e
out = {"platt": [round(float(pl.coef_[0, 0]), 4), round(float(pl.intercept_[0]), 4)], "per_class_test": {}}
for c in range(4):
    k = T[:, 2] == c; s, y = T[k, 1], T[k, 3]
    out["per_class_test"][NAMES[c]] = {"n_test": int(k.sum()), "n_val": int((V[:, 2] == c).sum()), "precision": round(float(y.mean()), 3),
        "mean_raw": round(float(s.mean()), 3), "mean_platt": round(float(cal(s).mean()), 3),
        "ECE_raw": round(ece(s, y), 3), "ECE_platt": round(ece(cal(s), y), 3)}
rng = np.random.default_rng(0); imgs = np.unique(T[:, 0]); br, bp = [], []
for _ in range(1000):
    sel = np.concatenate([np.flatnonzero(T[:, 0] == i) for i in rng.choice(imgs, len(imgs))])
    br.append(ece(T[sel, 1], T[sel, 3])); bp.append(ece(cal(T[sel, 1]), T[sel, 3]))
out["test_ECE_ci95"] = {"raw": [round(float(np.percentile(br, q)), 3) for q in (2.5, 97.5)],
                        "platt": [round(float(np.percentile(bp, q)), 3) for q in (2.5, 97.5)]}
(REPO / "outputs/evaluation/audit/calibration_per_class.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
