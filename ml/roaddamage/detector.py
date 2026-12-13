"""Thin wrapper around an Ultralytics YOLO detector."""
from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

from .config import load_config, resolve_device, resolve_path

log = logging.getLogger(__name__)


class ModelNotAvailableError(RuntimeError):
    """Raised when the configured model weights cannot be found/loaded."""


class RoadDamageDetector:
    def __init__(self, weights: str | Path | None = None, conf: float | None = None, iou: float | None = None,
                 imgsz: int | None = None, device: str | None = None, max_det: int | None = None):
        icfg = load_config()["inference"]
        self.weights = resolve_path(weights or load_config()["model"]["default_weights"])
        self.conf = conf if conf is not None else icfg["conf_threshold"]
        self._explicit_conf = conf is not None
        self.iou = iou if iou is not None else icfg["iou_threshold"]
        self.imgsz = imgsz or icfg["imgsz"]
        self.max_det = max_det or icfg["max_detections"]
        self.device = resolve_device(device or icfg["device"])
        if not self.weights.exists():
            raise ModelNotAvailableError(
                f"Model weights not found at '{self.weights}'. Train a model (python ml/train.py) or set "
                f"MODEL_PATH / model.default_weights to an existing .pt file.")
        from ultralytics import YOLO

        try:
            self.model = YOLO(str(self.weights), task="detect")
        except Exception as exc:  # corrupted file, wrong format ...
            raise ModelNotAvailableError(f"Could not load model '{self.weights}': {exc}") from exc
        self.names: dict[int, str] = dict(self.model.names)
        self.calibration = self._load_calibration()
        log.info("Loaded detector %s (%d classes) on %s", self.weights.name, len(self.names), self.device)

    def _load_calibration(self) -> dict | None:
        """Optional sidecar `<weights stem>.calibration.json` (written by ml/finalize/finalize_model.py).

        It holds per-class confidence thresholds and a monotone per-class map from the raw YOLO score to a
        calibrated probability that the detection is correct (IoU >= 0.5), both fitted on validation data only.
        It is used only if its SHA-256 matches the loaded weights, so it can never be applied to another model.
        """
        self.sha256 = hashlib.sha256(self.weights.read_bytes()).hexdigest()
        side = self.weights.with_suffix(".calibration.json")
        if not side.exists():
            return None
        cal = json.loads(side.read_text())
        cal["_file"] = side.name
        if cal.get("weights_sha256") != self.sha256:
            log.warning("Ignoring %s: it was fitted for different weights", side.name)
            return None
        cal["_thr"] = {self._class_id(k): float(v) for k, v in cal["thresholds"].items()}
        return cal

    def _class_id(self, name: str) -> int:
        return next(i for i, n in self.names.items() if n == name)

    def calibrate(self, class_name: str, raw: float) -> float:
        """Map a raw score to the calibrated probability (identity when no calibration is loaded)."""
        cal = self.calibration
        if cal is None:
            return raw
        p = cal["params"].get(class_name, cal["params"].get("all"))
        if cal["method"].endswith("platt"):
            s = min(max(raw, 1e-6), 1 - 1e-6)
            return float(1 / (1 + np.exp(-(p["a"] * np.log(s / (1 - s)) + p["b"]))))
        return float(np.interp(raw, p["x"], p["y"]))

    @property
    def uses_class_thresholds(self) -> bool:
        return self.calibration is not None and not self._explicit_conf

    @property
    def info(self) -> dict[str, Any]:
        out = {"weights": str(self.weights), "name": self.weights.name, "classes": list(self.names.values()),
               "conf_threshold": self.conf, "iou_threshold": self.iou, "imgsz": self.imgsz, "device": self.device,
               "size_mb": round(self.weights.stat().st_size / 1e6, 2), "sha256": self.sha256,
               "calibrated": self.calibration is not None}
        if self.calibration is not None:
            out["calibration_file"] = self.calibration["_file"]
            out["calibration_fitted_on"] = self.calibration.get("fitted_on")
        if self.uses_class_thresholds:
            out["conf_threshold"] = None
            out["class_thresholds"] = {self.names[k]: v for k, v in self.calibration["_thr"].items()}
            out["calibration_method"] = self.calibration["method"]
        return out

    def predict(self, image_bgr: np.ndarray, conf: float | None = None) -> tuple[list[dict], float]:
        """Run detection on a BGR image. Returns (detections, latency_ms)."""
        t0 = time.perf_counter()
        per_class = conf is None and self.uses_class_thresholds
        q = min(self.calibration["_thr"].values()) if per_class else (self.conf if conf is None else conf)
        res = self.model.predict(image_bgr, conf=q, iou=self.iou,
                                 imgsz=self.imgsz, device=self.device, max_det=self.max_det, verbose=False)[0]
        latency = (time.perf_counter() - t0) * 1000
        dets = []
        if res.boxes is not None and len(res.boxes):
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            cls = res.boxes.cls.cpu().numpy().astype(int)
            keep = [i for i in np.argsort(-confs)
                    if not per_class or confs[i] >= self.calibration["_thr"].get(int(cls[i]), q)]
            for rank, i in enumerate(keep, 1):
                name = self.names[int(cls[i])]
                dets.append({"index": rank, "class_id": int(cls[i]), "class_name": name,
                             # displayed confidence: calibrated probability of a correct detection when the
                             # model ships a calibration file, otherwise the raw score
                             "confidence": round(self.calibrate(name, float(confs[i])), 4),
                             "raw_confidence": round(float(confs[i]), 4),
                             "bbox": [round(float(v), 1) for v in xyxy[i]]})
        return dets, latency
