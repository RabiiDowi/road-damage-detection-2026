"""End-to-end analysis: image -> detections -> explanation -> severity -> recommendation."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import load_config
from .detector import RoadDamageDetector
from .explainability import YOLOExplainer
from .recommendation import RecommendationEngine
from .severity import SeverityEstimator
from .visualization import draw_boxes, overlay_heatmap

log = logging.getLogger(__name__)


@dataclass
class AnalysisResult:
    image_size: tuple[int, int]                  # (width, height)
    detections: list[dict[str, Any]]
    overall_severity: str | None
    overall_priority: str | None
    explanation_method: str | None
    timings_ms: dict[str, float]
    model: dict[str, Any]
    annotated: np.ndarray = field(repr=False)
    explanation: np.ndarray | None = field(repr=False, default=None)
    detection_explanations: list[np.ndarray] = field(repr=False, default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {"image_size": {"width": self.image_size[0], "height": self.image_size[1]},
                "num_detections": len(self.detections), "detections": self.detections,
                "overall_severity": self.overall_severity, "overall_priority": self.overall_priority,
                "explanation_method": self.explanation_method, "timings_ms": self.timings_ms, "model": self.model}


class RoadDamageAnalyzer:
    def __init__(self, weights: str | Path | None = None, explain: bool = True, xai_method: str | None = None,
                 conf: float | None = None):
        self.detector = RoadDamageDetector(weights, conf=conf)
        self.explainer = YOLOExplainer(self.detector.model, imgsz=self.detector.imgsz, method=xai_method) \
            if explain else None
        self.severity = SeverityEstimator.from_config()
        self.recommender = RecommendationEngine.from_config()
        self.xcfg = load_config()["explainability"]

    def analyze(self, image_bgr: np.ndarray) -> AnalysisResult:
        if image_bgr is None or image_bgr.ndim != 3:
            raise ValueError("Expected a decoded BGR colour image")
        h, w = image_bgr.shape[:2]
        dets, t_det = self.detector.predict(image_bgr)

        t0 = time.perf_counter()
        for d, s in zip(dets, self.severity.assess(dets, w, h)):
            d["severity"] = s.level
            d["severity_details"] = s.to_dict()
            rec = self.recommender.recommend(d["class_name"], s.level)
            d["recommendation"] = rec.to_dict()
            d["area_ratio"] = round((d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1]) / (w * h), 5)
        t_rules = (time.perf_counter() - t0) * 1000

        annotated = draw_boxes(image_bgr, dets, show_severity=True)
        explanation, per_det, method, t_xai = None, [], None, 0.0
        if self.explainer is not None:
            t0 = time.perf_counter()
            exps, combined, method = self.explainer.explain(image_bgr, dets)
            alpha, cmap = self.xcfg["overlay_alpha"], self.xcfg["colormap"]
            explanation = draw_boxes(overlay_heatmap(image_bgr, combined, alpha, cmap), dets) if dets else \
                overlay_heatmap(image_bgr, combined, alpha, cmap)
            for d, e in zip(dets, exps):
                d["explanation"] = {"method": e.method, "matched_iou": e.matched_iou,
                                    "matched_score": e.matched_score, "energy_in_box": e.energy_in_box}
                per_det.append(draw_boxes(overlay_heatmap(image_bgr, e.heatmap, alpha, cmap), [d]))
            t_xai = (time.perf_counter() - t0) * 1000

        return AnalysisResult(
            image_size=(w, h), detections=dets,
            overall_severity=self.severity.overall([d["severity"] for d in dets]),
            overall_priority=self.recommender.overall_priority([d["recommendation"]["priority"] for d in dets]),
            explanation_method=method,
            timings_ms={"detection": round(t_det, 1), "severity_and_rules": round(t_rules, 2),
                        "explanation": round(t_xai, 1)},
            model=self.detector.info, annotated=annotated, explanation=explanation, detection_explanations=per_det)

    @staticmethod
    def save_images(result: AnalysisResult, annotated_path: Path, explanation_path: Path | None,
                    per_detection_dir: Path | None = None, stem: str = "") -> dict[str, Any]:
        annotated_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(annotated_path), result.annotated)
        paths: dict[str, Any] = {"annotated": annotated_path, "explanation": None, "per_detection": []}
        if explanation_path is not None and result.explanation is not None:
            explanation_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(explanation_path), result.explanation)
            paths["explanation"] = explanation_path
        if per_detection_dir is not None:
            per_detection_dir.mkdir(parents=True, exist_ok=True)
            for i, img in enumerate(result.detection_explanations, 1):
                p = per_detection_dir / f"{stem}_det{i}.jpg"
                cv2.imwrite(str(p), img)
                paths["per_detection"].append(p)
        return paths
