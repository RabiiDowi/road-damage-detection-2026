"""REST endpoints."""
from __future__ import annotations

import logging
from typing import Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import text
from sqlalchemy.orm import Session

from app import __version__
from app.api.deps import get_analysis, get_reports
from app.config import get_settings
from app.database.session import get_db
from app.schemas.report import Health, ReportDetail, ReportList, Statistics
from app.services.analysis_service import AnalysisService
from app.services.performance import performance
from app.services.report_service import ReportService
from app.utils.images import InvalidImageError, validate_and_decode, validate_coordinates
from roaddamage.detector import ModelNotAvailableError

log = logging.getLogger(__name__)
router = APIRouter()


@router.get("/health", response_model=Health, tags=["system"])
def health(db: Session = Depends(get_db), analysis: AnalysisService = Depends(get_analysis)) -> Health:
    try:
        db.execute(text("SELECT 1"))
        db_status = "ok"
    except Exception as exc:  # pragma: no cover
        db_status = f"error: {exc}"
    return Health(status="ok" if analysis.ready and db_status == "ok" else "degraded", model_loaded=analysis.ready,
                  model_path=str(analysis.model_path), model_error=analysis.error, database=db_status,
                  version=__version__)


@router.get("/api/model", tags=["system"])
def model_info(analysis: AnalysisService = Depends(get_analysis)) -> dict:
    """Loaded model, classes, thresholds and the severity rules in force (for transparency in the UI)."""
    return analysis.info


@router.get("/api/performance", tags=["system"])
def model_performance(analysis: AnalysisService = Depends(get_analysis)) -> dict:
    """Measured held-out performance of the loaded model (only if the evaluation matches its SHA-256)."""
    if not analysis.ready:
        return {"available": False, "reason": f"Model not loaded: {analysis.error}"}
    return performance(analysis.info)


@router.post("/api/detect", response_model=ReportDetail, status_code=status.HTTP_201_CREATED, tags=["analysis"])
async def detect(
    image: UploadFile = File(..., description="Road image (JPEG/PNG/WEBP/BMP)"),
    latitude: float | None = Form(None, description="Optional latitude (WGS84)"),
    longitude: float | None = Form(None, description="Optional longitude (WGS84)"),
    db: Session = Depends(get_db),
    analysis: AnalysisService = Depends(get_analysis),
    reports: ReportService = Depends(get_reports),
) -> ReportDetail:
    """Detect road damage, estimate severity, explain and store the report."""
    settings = get_settings()
    data = await image.read()
    try:
        validate_coordinates(latitude, longitude)
        img = validate_and_decode(data, image.filename, image.content_type, int(settings.max_upload_mb * 1e6))
    except InvalidImageError as exc:
        raise HTTPException(422, detail=str(exc)) from exc
    if not analysis.ready:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail=f"Detection model is not available: {analysis.error}")
    try:
        result = await run_in_threadpool(analysis.analyze, img)
    except ModelNotAvailableError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except Exception as exc:
        log.exception("Analysis failed for %s", image.filename)
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Analysis failed; see server log.") from exc
    report = reports.create(db, img, result, image.filename or "upload", latitude, longitude,
                            model_name=analysis.model_path.name)
    return reports.to_detail(reports.get(db, report.id))


@router.get("/api/reports", response_model=ReportList, tags=["reports"])
def list_reports(
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    severity: Literal["Low", "Medium", "High"] | None = None,
    damage_type: str | None = None,
    has_location: bool | None = None,
    db: Session = Depends(get_db),
    reports: ReportService = Depends(get_reports),
) -> ReportList:
    total, items = reports.list(db, limit, offset, severity, damage_type, has_location)
    return ReportList(total=total, items=[reports.to_summary(r) for r in items])


@router.get("/api/reports/{report_id}", response_model=ReportDetail, tags=["reports"])
def get_report(report_id: int, db: Session = Depends(get_db),
               reports: ReportService = Depends(get_reports)) -> ReportDetail:
    r = reports.get(db, report_id)
    if r is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail=f"Report {report_id} not found")
    return reports.to_detail(r)


@router.delete("/api/reports/{report_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["reports"])
def delete_report(report_id: int, db: Session = Depends(get_db),
                  reports: ReportService = Depends(get_reports)) -> None:
    r = reports.get(db, report_id)
    if r is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail=f"Report {report_id} not found")
    reports.delete(db, r)
    log.info("Deleted report %d", report_id)


@router.get("/api/statistics", response_model=Statistics, tags=["reports"])
def statistics(db: Session = Depends(get_db), reports: ReportService = Depends(get_reports)) -> Statistics:
    return reports.statistics(db)
