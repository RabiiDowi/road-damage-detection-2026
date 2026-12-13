"""Measured performance of the deployed model, served to the UI.

Everything comes from the evaluation artefacts written by ml/finalize/*.py and ml/evaluate_explainability.py.
Nothing is hard-coded. The numbers are shown only if the artefacts were produced for exactly the weights
the backend has loaded (SHA-256 fingerprint); otherwise the endpoint says so instead of showing another
model's metrics.
"""
from __future__ import annotations

import json
from pathlib import Path

from app.config import REPO_ROOT

FINAL = REPO_ROOT / "outputs/evaluation/final_model"
CLASSES = ["longitudinal_crack", "transverse_crack", "alligator_crack", "pothole", "overall"]


def _load(p: Path) -> dict | None:
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def _rows(table: dict) -> list[dict]:
    keys = ("n_gt", "tp", "fp", "fn", "P", "R", "F1", "AP50", "AP50_95", "raw_mean", "raw_median", "cal_mean",
            "cal_median", "cal_mean_tp", "ECE_raw", "ECE_cal", "threshold")
    return [{"class": c, **{k: table[c].get(k) for k in keys}} for c in CLASSES]


def performance(model_info: dict) -> dict:
    ev = _load(FINAL / "final_evaluation.json")
    if ev is None:
        return {"available": False, "reason": "Evaluation artefacts not found (run ml/finalize/finalize_model.py)."}
    loaded_sha = model_info.get("sha256")
    if loaded_sha != ev.get("weights_sha256"):
        return {"available": False, "reason": "The stored evaluation was produced for different weights than the "
                                              "model currently loaded, so its metrics are not shown.",
                "loaded_sha256": loaded_sha, "evaluated_sha256": ev.get("weights_sha256")}
    pooled, unseen, sel = ev["pooled_CI_Japan_US"], ev["unseen_China_MotorBike"], ev["selection"]
    out = {
        "available": True,
        "model": {"run": ev["model"], "file": model_info.get("name"), "sha256": loaded_sha,
                  "calibration_file": model_info.get("calibration_file"),
                  "calibration_verified": bool(model_info.get("calibrated")),
                  "size_mb": model_info.get("size_mb")},
        "protocol": {
            "pooled_test": "Czech+India+Japan+US held-out test sets, pooled (counts and AP over all images)",
            "unseen_test": "China MotorBike, never used for training, validation, calibration, thresholds or final model selection",
            "matching": "IoU >= 0.5, same class, greedy by confidence; app post-processing (640 px, NMS 0.5)",
            "fitted_on": "val_b2 (Czech+India+Japan+US validation) only"},
        "pooled": {"n_images": pooled["n_images"], "rows": _rows(pooled["final_operating_point"]),
                   "f1_ci": {c: pooled["ci_before"][c]["F1"] for c in CLASSES}},
        "unseen": {"n_images": unseen["n_images"], "rows": _rows(unseen["final_operating_point"]),
                   "f1_ci": {c: unseen["ci_before"][c]["F1"] for c in CLASSES}},
        "thresholds": {
            "deployed": sel["chosen"]["thresholds"],
            "cv_f1": {k: v["F1_overall"] for k, v in sel["threshold_cv"].items()},
            "operating_points": {name: {"thresholds": {c: pooled[key][c]["threshold"] for c in CLASSES[:4]},
                                        **{m: pooled[key]["overall"][m] for m in ("P", "R", "F1", "tp", "fp", "fn")}}
                                 for name, key in [("default_0.25", "before_default_0.25"),
                                                   ("val_optimised_per_class", "after_optimised_candidate"),
                                                   ("precision_0.70_target", "supplementary_precision70")]}},
        "calibration": {"method": ev["calibration"]["method"], "cv": sel["calibration_cv"],
                        "reliability": _load(FINAL / "reliability.json")},
    }
    lat = _load(FINAL / "latency.json")
    if lat:
        out["latency"] = {"machine": lat.get("machine"), "models": lat["models"]}
    sev = _load(FINAL / "severity_check.json")
    if sev:
        out["severity_check"] = {k: sev[k] for k in ("images", "detections", "fallback_recommendations", "flag",
                                                     "severity_agreement_pred_vs_gt_box", "verification_threshold_calibrated")}
    stem = Path(model_info.get("name", "")).stem
    xai = _load(REPO_ROOT / "outputs/evaluation" / stem / "xai_v2" / "summary.json")
    if xai:
        out["xai"] = xai
    return out
