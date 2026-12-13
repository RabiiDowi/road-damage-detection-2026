"""Severity and recommendation checks for the final model on the pooled CI+Japan+US test sets.

1. Coverage: every detection gets a severity level and a rule-based recommendation (no fallback).
2. Severity agreement: for each correct detection (TP, IoU >= 0.5), the base severity computed from
   the predicted box vs from its matched ground-truth box (same rules, same image). This measures how
   much box-localisation error changes the severity the app reports.
3. Distribution of severity / priority per class and the share flagged "needs verification"
   (calibrated confidence < verification_confidence), with the observed precision of flagged vs
   unflagged detections (the flag is only useful if flagged detections really are less reliable).
Usage: python ml/finalize/severity_check.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "ml")); sys.path.insert(0, str(REPO / "ml/kaggle"))
from analyze_session import img_path, lbl_path, list_path  # noqa: E402
from eval_lists import NAMES, iou_matrix, load_gt  # noqa: E402
from roaddamage.pipeline import RoadDamageAnalyzer  # noqa: E402

OUT = REPO / "outputs/evaluation/final_model/severity_check.json"


def main():
    an = RoadDamageAnalyzer(explain=False)
    sev, rec = an.severity, an.recommender
    names = [x.strip() for t in ["test_ci", "test_japan", "test_us"] for x in list_path(t).read_text().splitlines() if x.strip()]
    dist = defaultdict(Counter); prio = defaultdict(Counter); fallback = 0; n_det = 0
    agree = defaultdict(lambda: np.zeros((3, 3), int)); escal = 0
    flag = {"flagged": [0, 0], "unflagged": [0, 0]}   # [tp, total]
    L = ["Low", "Medium", "High"]
    for n in names:
        img = cv2.imread(str(img_path(n))); h, w = img.shape[:2]
        res = an.analyze(img)
        gb, gc = load_gt(lbl_path(n), w, h)
        gts = [{"class_name": NAMES[c], "bbox": list(b), "confidence": None} for b, c in zip(gb, gc)]
        gsev = sev.assess(gts, w, h)
        used = np.zeros(len(gb), bool)
        ious = iou_matrix(np.array([d["bbox"] for d in res.detections]).reshape(-1, 4), gb)
        for i, d in enumerate(res.detections):   # detections are sorted by confidence: greedy matching
            n_det += 1
            sd = d["severity_details"]
            dist[d["class_name"]][d["severity"]] += 1; prio[d["class_name"]][d["recommendation"]["priority"]] += 1
            escal += bool(sd["escalated_by_cluster"])
            if d["recommendation"]["rule_group"] == "fallback":
                fallback += 1
            j = None
            if len(gb):
                cand = [(ious[i, k], k) for k in range(len(gb)) if not used[k] and gc[k] == d["class_id"]]
                if cand and max(cand)[0] >= 0.5:
                    j = max(cand)[1]; used[j] = True
            key = "flagged" if sd["needs_verification"] else "unflagged"
            flag[key][1] += 1; flag[key][0] += j is not None
            if j is not None:
                agree[d["class_name"]][L.index(gsev[j].base_level), L.index(sd["base_level"])] += 1
    out = {"images": len(names), "detections": n_det, "fallback_recommendations": fallback,
           "cluster_escalations": escal,
           "verification_threshold_calibrated": sev.verify_conf,
           "flag": {k: {"n": v[1], "share": round(v[1] / n_det, 3), "observed_precision": round(v[0] / v[1], 3) if v[1] else None}
                    for k, v in flag.items()},
           "severity_distribution": {k: dict(v) for k, v in dist.items()},
           "priority_distribution": {k: dict(v) for k, v in prio.items()},
           "severity_agreement_pred_vs_gt_box": {}}
    for c, m in agree.items():
        tot = m.sum()
        out["severity_agreement_pred_vs_gt_box"][c] = {
            "n_tp": int(tot), "exact": round(float(np.trace(m)) / tot, 3) if tot else None,
            "within_one_level": round(float(m.sum() - m[0, 2] - m[2, 0]) / tot, 3) if tot else None,
            "pred_higher": round(float(np.triu(m, 1).sum()) / tot, 3) if tot else None,
            "pred_lower": round(float(np.tril(m, -1).sum()) / tot, 3) if tot else None,
            "confusion_rows_gt_cols_pred_LMH": m.tolist()}
    m = sum(agree.values()); out["severity_agreement_pred_vs_gt_box"]["overall"] = {
        "n_tp": int(m.sum()), "exact": round(float(np.trace(m)) / m.sum(), 3),
        "within_one_level": round(float(m.sum() - m[0, 2] - m[2, 0]) / m.sum(), 3)}
    OUT.write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
