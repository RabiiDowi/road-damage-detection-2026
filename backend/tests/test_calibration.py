"""Calibration sidecar of the final model: applied only to the weights it was fitted for, monotone,
and it changes the displayed confidence but never which detections are reported."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from conftest import DEFAULT_WEIGHTS, REPO, sample_image
from roaddamage.detector import RoadDamageDetector

SIDE = DEFAULT_WEIGHTS.with_suffix(".calibration.json")
pytestmark = pytest.mark.skipif(not (DEFAULT_WEIGHTS.exists() and SIDE.exists()), reason="final model not available")


def test_sidecar_matches_weights_and_was_fitted_on_validation():
    import hashlib
    cal = json.loads(SIDE.read_text())
    assert cal["weights_sha256"] == hashlib.sha256(DEFAULT_WEIGHTS.read_bytes()).hexdigest()
    assert "val_b2" in cal["fitted_on"] and "test" not in cal["fitted_on"].lower()
    assert set(cal["thresholds"]) == {"longitudinal_crack", "transverse_crack", "alligator_crack", "pothole"}


def test_calibration_is_monotone_and_bounded():
    det = RoadDamageDetector(DEFAULT_WEIGHTS)
    s = np.linspace(0.05, 0.99, 50)
    for name in det.names.values():
        c = np.array([det.calibrate(name, float(x)) for x in s])
        assert np.all(np.diff(c) >= 0) and c.min() > 0 and c.max() < 1


def test_calibration_changes_confidence_not_detections():
    img_path = sample_image()
    if img_path is None:
        pytest.skip("no sample image")
    img = cv2.imread(str(img_path))
    det = RoadDamageDetector(DEFAULT_WEIGHTS)
    dets, _ = det.predict(img)
    raw = RoadDamageDetector(DEFAULT_WEIGHTS, conf=0.25)   # explicit global threshold, same 0.25 cut
    rdets, _ = raw.predict(img)
    assert [d["bbox"] for d in dets] == [d["bbox"] for d in rdets]
    for d in dets:
        assert d["raw_confidence"] >= det.calibration["_thr"][d["class_id"]]
        assert abs(d["confidence"] - det.calibrate(d["class_name"], d["raw_confidence"])) < 1e-3


def test_sidecar_is_ignored_for_other_weights(tmp_path):
    other = REPO / "models/yolo11n_rdd_full640.pt"
    if not other.exists():
        pytest.skip("comparison model missing")
    w = tmp_path / "other.pt"; shutil.copy(other, w)
    shutil.copy(SIDE, w.with_suffix(".calibration.json"))   # wrong model -> SHA mismatch
    det = RoadDamageDetector(w)
    assert det.calibration is None and det.info["calibrated"] is False
