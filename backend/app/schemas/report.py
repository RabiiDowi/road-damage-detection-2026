"""Pydantic response models."""
from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class BoundingBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class DetectionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    index_in_image: int
    damage_type: str
    confidence: float = Field(description="displayed confidence: calibrated probability of a correct detection "
                                          "when the model ships a calibration, otherwise the raw score")
    raw_confidence: float | None = Field(None, description="raw YOLO score (None for reports made before it was stored)")
    bounding_box: BoundingBox
    area_ratio: float
    severity: str
    severity_metric: str
    severity_metric_value: float
    severity_explanation: str
    escalated_by_cluster: bool
    needs_verification: bool
    recommendation: str
    recommendation_label: str = "Suggested maintenance action"
    priority: str
    explanation_image_url: str | None
    xai_energy_in_box: float | None


class ReportSummary(BaseModel):
    id: int
    original_filename: str
    latitude: float | None
    longitude: float | None
    num_detections: int
    overall_severity: str | None
    overall_priority: str | None
    primary_damage_type: str | None = Field(None, description="class of the highest-confidence detection")
    max_confidence: float | None
    image_url: str
    annotated_image_url: str
    explanation_image_url: str | None
    created_at: datetime


class ReportDetail(ReportSummary):
    image_width: int
    image_height: int
    model_name: str
    explanation_method: str | None
    inference_ms: float
    explanation_ms: float
    disclaimer: str
    detections: list[DetectionOut]


class ReportList(BaseModel):
    total: int
    items: list[ReportSummary]


class Statistics(BaseModel):
    total_reports: int
    reports_with_damage: int
    reports_with_location: int
    total_detections: int
    detections_by_class: dict[str, int]
    severity_distribution: dict[str, int]
    report_severity_distribution: dict[str, int]
    priority_distribution: dict[str, int]
    average_confidence: float | None
    needs_verification: int


class Health(BaseModel):
    status: str
    model_loaded: bool
    model_path: str
    model_error: str | None
    database: str
    version: str
