"""Interpretable, rule-based severity estimation for detected road damage.

This is a PROTOTYPE layer: it estimates the *apparent* extent of a defect in
the image, not its physical depth or structural condition. All thresholds are
read from ``ml/configs/severity.yaml``; see docs/SEVERITY_AND_RECOMMENDATIONS.md.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Any

LEVELS = ["Low", "Medium", "High"]


@dataclass
class SeverityResult:
    level: str
    metric: str
    metric_value: float
    thresholds: list[float]
    base_level: str
    escalated_by_cluster: bool
    neighbours: int
    needs_verification: bool
    explanation: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SeverityEstimator:
    def __init__(self, config: dict[str, Any]):
        self.cfg = config
        self.road_fraction = float(config.get("road_region_fraction", 1.0))
        if not 0 < self.road_fraction <= 1:
            raise ValueError("road_region_fraction must be in (0, 1]")
        self.class_rules = config.get("classes", {})
        self.default_rule = config.get("default", {"metric": "area_ratio", "thresholds": [0.02, 0.08]})
        self.cluster = config.get("clustering", {"enabled": False})
        self.verify_conf = float(config.get("verification_confidence", 0.0))
        for name, rule in {**self.class_rules, "default": self.default_rule}.items():
            t = rule["thresholds"]
            if len(t) != 2 or not t[0] < t[1]:
                raise ValueError(f"severity thresholds for '{name}' must be [low_max, medium_max] ascending")
            if rule["metric"] not in ("area_ratio", "length_ratio"):
                raise ValueError(f"unknown severity metric '{rule['metric']}' for '{name}'")

    @classmethod
    def from_config(cls) -> "SeverityEstimator":
        from .config import load_config

        return cls(load_config("severity.yaml"))

    # ------------------------------------------------------------------
    def compute_metric(self, metric: str, bbox: list[float], img_w: int, img_h: int) -> float:
        x1, y1, x2, y2 = bbox
        bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
        if metric == "area_ratio":
            road_area = img_w * img_h * self.road_fraction
            return (bw * bh) / road_area
        if metric == "length_ratio":
            # extent along the dominant direction, relative to the road region in that direction
            return max(bw / img_w, bh / (img_h * self.road_fraction))
        raise ValueError(metric)

    @staticmethod
    def level_from(value: float, thresholds: list[float]) -> str:
        low_max, med_max = thresholds
        if value < low_max:
            return "Low"
        if value < med_max:
            return "Medium"
        return "High"

    def _neighbours(self, idx: int, detections: list[dict], img_w: int, img_h: int) -> int:
        if not self.cluster.get("enabled"):
            return 0
        radius = float(self.cluster["radius_ratio"]) * math.hypot(img_w, img_h)
        x1, y1, x2, y2 = detections[idx]["bbox"]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        n = 0
        for j, d in enumerate(detections):
            if j == idx:
                continue
            a1, b1, a2, b2 = d["bbox"]
            if math.hypot((a1 + a2) / 2 - cx, (b1 + b2) / 2 - cy) <= radius:
                n += 1
        return n

    def assess(self, detections: list[dict], img_w: int, img_h: int) -> list[SeverityResult]:
        """Assess every detection of one image. Detections need ``class_name``, ``bbox``, ``confidence``."""
        results = []
        for i, d in enumerate(detections):
            rule = self.class_rules.get(d["class_name"], self.default_rule)
            value = self.compute_metric(rule["metric"], d["bbox"], img_w, img_h)
            base = self.level_from(value, rule["thresholds"])
            level = base
            n = self._neighbours(i, detections, img_w, img_h)
            escalated = False
            if self.cluster.get("enabled") and n >= int(self.cluster["min_neighbours"]) and base != "High":
                level = LEVELS[LEVELS.index(base) + 1]
                escalated = True
            needs_verif = d.get("confidence") is not None and d["confidence"] < self.verify_conf
            label = "road area" if rule["metric"] == "area_ratio" else "road-region width/height"
            expl = (f"{rule['metric']} = {value:.3f} (share of {label}); thresholds "
                    f"Low < {rule['thresholds'][0]} <= Medium < {rule['thresholds'][1]} <= High -> {base}")
            if escalated:
                expl += f"; raised to {level} because {n} other defects are nearby"
            if needs_verif:
                expl += f"; confidence below {self.verify_conf:.2f}, manual verification advised"
            results.append(SeverityResult(level, rule["metric"], round(value, 5), list(rule["thresholds"]), base,
                                          escalated, n, needs_verif, expl))
        return results

    @staticmethod
    def overall(levels: list[str]) -> str | None:
        """Report-level severity = worst detection severity (None if no detections)."""
        if not levels:
            return None
        return max(levels, key=LEVELS.index)
