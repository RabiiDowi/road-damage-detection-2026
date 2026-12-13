"""Tests added after the December 2026 audit.

* XAI deletion test: exactly k% of pixels are deleted, even for heatmaps that are mostly exact zeros
  (regression test for the v1 bug that greyed out the whole image).
* Detection -> anchor association is one-to-one, also for overlapping same-class detections.
* Missing XAI results: analysis without the explainer still produces a valid, storable report.
* Dataset leakage: the deployed model's val/test files equal the baseline's, the splits are disjoint,
  and no training image shares a 25-frame group with a val/test image.
"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from conftest import DEFAULT_WEIGHTS, REPO

from evaluate_explainability import matched_random_mask, topk_mask
from roaddamage.explainability import YOLOExplainer

needs_model = pytest.mark.skipif(not DEFAULT_WEIGHTS.exists(), reason="deployed weights not present")
SUBSET = REPO / "data" / "processed" / "rdd_subset"
FULL = REPO / "data" / "processed" / "rdd_full640"
needs_data = pytest.mark.skipif(not (SUBSET / "manifest.csv").exists() or not (FULL / "images").exists(),
                                reason="processed datasets not present")


# ---------------------------------------------------------------- deletion masks
@pytest.mark.parametrize("frac", [0.01, 0.03, 0.05, 0.10, 0.20])
def test_topk_mask_deletes_exactly_k_percent_of_sparse_map(frac):
    rng = np.random.default_rng(0)
    hm = np.zeros((120, 160), np.float32)
    hm[50:60, 70:80] = rng.random((10, 10)) + 0.1        # only ~0.5% non-zero, like a HiResCAM map
    m = topk_mask(hm, frac, rng)
    assert m.sum() == round(frac * hm.size)
    # all non-zero pixels rank first
    assert m[50:60, 70:80].all() or m.sum() < 100
    # legacy v1 rule deleted the whole image for such maps
    assert (hm >= np.quantile(hm, 1 - frac)).all()


def test_matched_random_mask_has_same_in_and_out_of_box_counts():
    rng = np.random.default_rng(1)
    ref = np.zeros((100, 100), bool)
    ref[10:30, 10:30] = True        # 400 px, 300 inside the box below, 100 outside
    ref[10:30, 30:35] = False
    box = [10, 10, 30, 25]          # x1, y1, x2, y2
    m = matched_random_mask(ref, box, rng)
    inbox = np.zeros_like(ref); inbox[10:25, 10:30] = True
    assert (m & inbox).sum() == (ref & inbox).sum()
    assert (m & ~inbox).sum() == (ref & ~inbox).sum()


# ---------------------------------------------------------------- anchor association
def test_match_anchors_is_one_to_one_for_overlapping_detections():
    # anchor 0 is the best match for BOTH detections under an independent argmax
    boxes = torch.tensor([[0, 0, 10, 10], [0, 0, 11, 11], [50, 50, 60, 60]], dtype=torch.float32)
    probs = torch.tensor([[0.9, 0.8, 0.1]])               # one class
    dets = [torch.tensor([0, 0, 10, 10.]), torch.tensor([0, 0, 10.5, 10.5])]
    idx = YOLOExplainer.match_anchors(boxes, probs, dets, [0, 0])
    assert idx[0] == 0 and idx[1] == 1


@needs_model
def test_gradcam_on_image_with_overlapping_detections():
    from roaddamage.detector import RoadDamageDetector

    img_path = REPO / "demo_images" / "India_006444.jpg"   # two nested alligator-crack boxes
    if not img_path.exists():
        pytest.skip("demo image missing")
    det = RoadDamageDetector(DEFAULT_WEIGHTS)
    exp = YOLOExplainer(det.model, imgsz=det.imgsz)
    img = cv2.imread(str(img_path))
    dets, _ = det.predict(img)
    assert len(dets) >= 2
    exps = exp.gradcam(img, dets)
    anchors = [e.anchor_index for e in exps]
    assert len(set(anchors)) == len(anchors)
    for d, e in zip(dets, exps):
        # the explainer works on the raw head scores; the displayed confidence may be calibrated
        assert e.matched_iou >= 0.9 and abs(e.matched_score - d["raw_confidence"]) < 0.05
        assert e.heatmap.shape == img.shape[:2] and 0.0 <= e.heatmap.min() and e.heatmap.max() <= 1.0


# ---------------------------------------------------------------- missing XAI results
@needs_model
def test_analysis_without_explanations_is_storable(tmp_path):
    from sqlalchemy.orm import Session

    from app.database.session import init_engine
    from app.services.report_service import ReportService
    from roaddamage.pipeline import RoadDamageAnalyzer

    img = cv2.imread(str(REPO / "demo_images" / "India_005612.jpg"))
    if img is None:
        pytest.skip("demo image missing")
    res = RoadDamageAnalyzer(DEFAULT_WEIGHTS, explain=False).analyze(img)
    assert res.explanation is None and res.detection_explanations == [] and res.explanation_method is None
    assert all("explanation" not in d for d in res.detections)
    engine = init_engine(f"sqlite:///{tmp_path / 'x.db'}")
    with Session(engine, expire_on_commit=False) as db:
        rep = ReportService(tmp_path / "storage").create(db, img, res, "x.jpg", None, None, "m")
        assert rep.explanation_image_path is None
        assert all(d.explanation_image_path is None and d.xai_energy_in_box is None for d in rep.detections)


@needs_model
def test_explainer_with_no_detections_falls_back_to_eigencam():
    from roaddamage.detector import RoadDamageDetector

    det = RoadDamageDetector(DEFAULT_WEIGHTS)
    exp = YOLOExplainer(det.model, imgsz=det.imgsz)
    img = np.full((480, 640, 3), 114, np.uint8)
    exps, combined, method = exp.explain(img, [])
    assert exps == [] and method == "eigencam" and combined.shape == img.shape[:2]
    assert exp.gradcam(img, []) == []


# ---------------------------------------------------------------- dataset leakage
def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _group(country: str, stem: str):
    digits = "".join(c for c in stem if c.isdigit())
    return country, int(digits) // 25


@needs_data
@pytest.mark.parametrize("split", ["val", "test"])
def test_eval_splits_identical_between_baseline_and_deployed_dataset(split):
    for sub in ("images", "labels"):
        a = {p.name: _sha(p) for p in (SUBSET / sub / split).iterdir()}
        b = {p.name: _sha(p) for p in (FULL / sub / split).iterdir()}
        assert a == b and len(a) > 0


@needs_data
def test_no_split_overlap_and_no_frame_group_leakage():
    rows = list(csv.DictReader(open(SUBSET / "manifest.csv")))
    stems = {s: {Path(r["image"]).stem for r in rows if r["split"] == s} for s in ("train", "val", "test")}
    assert not stems["train"] & stems["val"] and not stems["train"] & stems["test"] and not stems["val"] & stems["test"]
    country = {Path(r["image"]).stem: r["country"] for r in rows}
    blocked = {_group(country[s], s) for s in stems["val"] | stems["test"]}
    full_train = [p.stem for p in (FULL / "images" / "train").glob("*.jpg")]
    assert len(full_train) > len(stems["train"])
    leaks = [s for s in full_train if _group(s.split("_")[0], s) in blocked]
    assert leaks == [], f"{len(leaks)} training images share a frame group with val/test, e.g. {leaks[:3]}"
    # baseline: groups never straddle splits
    tr = {_group(country[s], s) for s in stems["train"]}
    assert not tr & blocked
