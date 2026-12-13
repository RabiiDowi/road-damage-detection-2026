"""ORM models: one Report (uploaded image) has many Detections (bounding boxes)."""
from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.session import Base


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Report(Base):
    __tablename__ = "road_damage_reports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    original_filename: Mapped[str] = mapped_column(String(255))
    image_path: Mapped[str] = mapped_column(String(500))
    annotated_image_path: Mapped[str] = mapped_column(String(500))
    explanation_image_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    latitude: Mapped[float | None] = mapped_column(Float, nullable=True, index=True)
    longitude: Mapped[float | None] = mapped_column(Float, nullable=True, index=True)
    image_width: Mapped[int] = mapped_column(Integer)
    image_height: Mapped[int] = mapped_column(Integer)
    num_detections: Mapped[int] = mapped_column(Integer, default=0)
    overall_severity: Mapped[str | None] = mapped_column(String(10), nullable=True, index=True)
    overall_priority: Mapped[str | None] = mapped_column(String(10), nullable=True)
    model_name: Mapped[str] = mapped_column(String(100))
    explanation_method: Mapped[str | None] = mapped_column(String(20), nullable=True)
    inference_ms: Mapped[float] = mapped_column(Float)
    explanation_ms: Mapped[float] = mapped_column(Float, default=0.0)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, index=True)

    detections: Mapped[list["Detection"]] = relationship(
        back_populates="report", cascade="all, delete-orphan", order_by="Detection.index_in_image")


class Detection(Base):
    __tablename__ = "detections"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    report_id: Mapped[int] = mapped_column(ForeignKey("road_damage_reports.id", ondelete="CASCADE"), index=True)
    index_in_image: Mapped[int] = mapped_column(Integer)
    damage_type: Mapped[str] = mapped_column(String(50), index=True)
    confidence: Mapped[float] = mapped_column(Float)          # displayed (calibrated when the model ships a calibration)
    raw_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)  # raw YOLO score
    bbox_x1: Mapped[float] = mapped_column(Float)
    bbox_y1: Mapped[float] = mapped_column(Float)
    bbox_x2: Mapped[float] = mapped_column(Float)
    bbox_y2: Mapped[float] = mapped_column(Float)
    area_ratio: Mapped[float] = mapped_column(Float)
    severity: Mapped[str] = mapped_column(String(10), index=True)
    severity_metric: Mapped[str] = mapped_column(String(20))
    severity_metric_value: Mapped[float] = mapped_column(Float)
    severity_explanation: Mapped[str] = mapped_column(Text)
    escalated_by_cluster: Mapped[bool] = mapped_column(Boolean, default=False)
    needs_verification: Mapped[bool] = mapped_column(Boolean, default=False)
    recommendation: Mapped[str] = mapped_column(Text)
    priority: Mapped[str] = mapped_column(String(10))
    explanation_image_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    xai_energy_in_box: Mapped[float | None] = mapped_column(Float, nullable=True)

    report: Mapped[Report] = relationship(back_populates="detections")
