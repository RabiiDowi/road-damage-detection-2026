"""FastAPI application entrypoint.

Run the whole application (API + built web interface on one port):  ./start.sh
Development (API only, with the Vite dev server on :5173):
    .venv/bin/uvicorn app.main:app --app-dir backend --reload --port 8000
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app import __version__
from app.api.routes import router
from app.config import REPO_ROOT, get_settings
from app.database.session import init_engine
from app.services.analysis_service import AnalysisService
from app.services.report_service import ReportService


def create_app() -> FastAPI:
    settings = get_settings()
    logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("app")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        init_engine(settings.sqlalchemy_url)
        if settings.load_model_on_startup:
            app.state.analysis.load()
        log.info("Startup complete. model_loaded=%s db=%s storage=%s", app.state.analysis.ready,
                 settings.sqlalchemy_url, settings.storage_path)
        yield

    app = FastAPI(title="Road Damage AI", version=__version__, lifespan=lifespan,
                  description="Explainable road damage detection, severity assessment, maintenance suggestions "
                              "and geospatial reporting.")
    app.state.analysis = AnalysisService(settings.model_file, settings.xai_method)
    app.state.reports = ReportService(settings.storage_path)

    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_list, allow_methods=["*"], allow_headers=["*"])
    app.include_router(router)
    app.mount("/media", StaticFiles(directory=settings.storage_path), name="media")

    # Serve the production build of the React interface (frontend/dist) from the same origin, so the whole
    # application runs from one process and one URL. Unknown paths fall back to index.html (client-side routes).
    dist = REPO_ROOT / "frontend" / "dist"
    if (dist / "index.html").exists():
        app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")
        reserved = ("api/", "media/", "health", "docs", "redoc", "openapi.json")

        @app.get("/{path:path}", include_in_schema=False)
        async def spa(path: str):
            if path.startswith(reserved):
                return JSONResponse(status_code=404, content={"detail": "Not Found"})
            f = (dist / path).resolve()
            if path and f.is_file() and dist.resolve() in f.parents:
                return FileResponse(f)
            return FileResponse(dist / "index.html")

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception):  # pragma: no cover
        log.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(status_code=500, content={"detail": "Internal server error"})

    return app


app = create_app()
