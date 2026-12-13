from fastapi import Request

from app.services.analysis_service import AnalysisService
from app.services.report_service import ReportService


def get_analysis(request: Request) -> AnalysisService:
    return request.app.state.analysis


def get_reports(request: Request) -> ReportService:
    return request.app.state.reports
