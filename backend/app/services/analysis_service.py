"""Holds the loaded AI pipeline. No fallback/mock predictions: if the model is missing, analysis is refused."""
from __future__ import annotations

import logging
import threading
from pathlib import Path

import numpy as np

from roaddamage.detector import ModelNotAvailableError
from roaddamage.pipeline import AnalysisResult, RoadDamageAnalyzer

log = logging.getLogger(__name__)


class AnalysisService:
    def __init__(self, model_path: Path, xai_method: str = "gradcam"):
        self.model_path = model_path
        self.xai_method = xai_method
        self.analyzer: RoadDamageAnalyzer | None = None
        self.error: str | None = None
        self._lock = threading.Lock()  # the explainer runs autograd on a shared module; serialise requests

    def load(self) -> bool:
        try:
            self.analyzer = RoadDamageAnalyzer(self.model_path, explain=True, xai_method=self.xai_method)
            self.error = None
            # warm-up: the first forward pass (kernel compilation, allocator) is much slower than later ones
            self.analyzer.analyze(np.full((480, 640, 3), 114, np.uint8))
            log.info("Model loaded: %s (XAI: %s)", self.model_path, self.xai_method)
        except (ModelNotAvailableError, ValueError) as exc:
            self.analyzer = None
            self.error = str(exc)
            log.error("Model not available: %s", exc)
        return self.analyzer is not None

    @property
    def ready(self) -> bool:
        return self.analyzer is not None

    def analyze(self, image: np.ndarray) -> AnalysisResult:
        if self.analyzer is None:
            raise ModelNotAvailableError(self.error or "Model not loaded")
        with self._lock:
            return self.analyzer.analyze(image)

    @property
    def info(self) -> dict:
        if self.analyzer is None:
            return {"loaded": False, "model_path": str(self.model_path), "error": self.error}
        a = self.analyzer
        return {"loaded": True, **a.detector.info, "explanation_method": self.xai_method,
                "severity_rules": a.severity.cfg, "recommendation_label": a.recommender.label,
                "disclaimer": a.recommender.disclaimer}
