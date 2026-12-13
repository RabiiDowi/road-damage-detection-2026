"""API tests. Tests marked with `client_with_model` run the real trained detector (skipped if absent)."""
from __future__ import annotations

import io

import cv2
import numpy as np
from sqlalchemy import inspect

from app.database.session import get_engine


def png_bytes(w=64, h=48) -> bytes:
    ok, buf = cv2.imencode(".png", np.full((h, w, 3), 128, np.uint8))
    return buf.tobytes()


# ------------------------------------------------------------------ system / validation (no model needed)
def test_health_reports_missing_model(client_no_model):
    r = client_no_model.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["model_loaded"] is False
    assert body["status"] == "degraded"
    assert body["database"] == "ok"
    assert "not found" in body["model_error"]


def test_database_tables_created(client_no_model):
    tables = set(inspect(get_engine()).get_table_names())
    assert {"road_damage_reports", "detections"} <= tables
    fks = inspect(get_engine()).get_foreign_keys("detections")
    assert fks[0]["referred_table"] == "road_damage_reports"


def test_detect_without_model_returns_503(client_no_model):
    r = client_no_model.post("/api/detect", files={"image": ("a.png", png_bytes(), "image/png")})
    assert r.status_code == 503
    assert "not available" in r.json()["detail"]


def test_invalid_file_type_rejected(client_no_model):
    r = client_no_model.post("/api/detect", files={"image": ("notes.txt", b"hello world", "text/plain")})
    assert r.status_code == 422
    assert "Unsupported file type" in r.json()["detail"]


def test_corrupted_image_rejected(client_no_model):
    r = client_no_model.post("/api/detect", files={"image": ("broken.jpg", b"\xff\xd8\xff garbage", "image/jpeg")})
    assert r.status_code == 422
    assert "could not be decoded" in r.json()["detail"]


def test_empty_file_rejected(client_no_model):
    r = client_no_model.post("/api/detect", files={"image": ("e.jpg", b"", "image/jpeg")})
    assert r.status_code == 422


def test_too_small_image_rejected(client_no_model):
    r = client_no_model.post("/api/detect", files={"image": ("tiny.png", png_bytes(10, 10), "image/png")})
    assert r.status_code == 422
    assert "outside the supported range" in r.json()["detail"]


def test_missing_file_field(client_no_model):
    assert client_no_model.post("/api/detect").status_code == 422


def test_invalid_coordinates(client_no_model):
    f = {"image": ("a.png", png_bytes(), "image/png")}
    r = client_no_model.post("/api/detect", files=f, data={"latitude": "123", "longitude": "10"})
    assert r.status_code == 422 and "Latitude" in r.json()["detail"]
    r = client_no_model.post("/api/detect", files=f, data={"latitude": "45"})
    assert r.status_code == 422 and "both" in r.json()["detail"]


def test_unknown_report_404(client_no_model):
    assert client_no_model.get("/api/reports/999").status_code == 404
    assert client_no_model.delete("/api/reports/999").status_code == 404


def test_empty_reports_and_statistics(client_no_model):
    assert client_no_model.get("/api/reports").json() == {"total": 0, "items": []}
    s = client_no_model.get("/api/statistics").json()
    assert s["total_reports"] == 0 and s["total_detections"] == 0


# ------------------------------------------------------------------ real model
def test_health_with_model(client_with_model):
    body = client_with_model.get("/health").json()
    assert body["model_loaded"] is True and body["status"] == "ok"
    info = client_with_model.get("/api/model").json()
    assert info["loaded"] and "pothole" in info["classes"]


def test_upload_analyze_retrieve_delete(client_with_model, road_image_bytes):
    c = client_with_model
    r = c.post("/api/detect", files={"image": ("road.jpg", road_image_bytes, "image/jpeg")},
               data={"latitude": "50.0755", "longitude": "14.4378"})
    assert r.status_code == 201, r.text
    rep = r.json()
    assert rep["latitude"] == 50.0755 and rep["longitude"] == 14.4378
    assert rep["num_detections"] == len(rep["detections"])
    assert rep["explanation_method"] in ("gradcam", "eigencam")
    assert rep["created_at"].endswith(("Z", "+00:00"))
    for d in rep["detections"]:
        assert 0 < d["confidence"] <= 1
        bb = d["bounding_box"]
        assert 0 <= bb["x1"] < bb["x2"] <= rep["image_width"] and 0 <= bb["y1"] < bb["y2"] <= rep["image_height"]
        assert d["severity"] in ("Low", "Medium", "High")
        assert d["recommendation"] and d["recommendation_label"] == "Suggested maintenance action"
        assert d["explanation_image_url"]
    # images are served
    for url in (rep["image_url"], rep["annotated_image_url"], rep["explanation_image_url"]):
        resp = c.get(url)
        assert resp.status_code == 200 and resp.headers["content-type"] == "image/jpeg"

    # retrieval
    got = c.get(f"/api/reports/{rep['id']}").json()
    assert got["id"] == rep["id"] and len(got["detections"]) == rep["num_detections"]
    lst = c.get("/api/reports", params={"has_location": True}).json()
    assert any(i["id"] == rep["id"] for i in lst["items"])
    stats = c.get("/api/statistics").json()
    assert stats["total_reports"] >= 1 and stats["reports_with_location"] >= 1
    assert stats["total_detections"] == sum(stats["detections_by_class"].values())

    # delete removes DB rows (cascade) and files
    files = [c.storage / rep["image_url"].removeprefix("/media/")]
    assert all(f.exists() for f in files)
    assert c.delete(f"/api/reports/{rep['id']}").status_code == 204
    assert c.get(f"/api/reports/{rep['id']}").status_code == 404
    assert not any(f.exists() for f in files)


def test_upload_without_location_and_plain_image(client_with_model):
    """A uniform grey image has no damage: the report is stored with zero detections, no fake output."""
    r = client_with_model.post("/api/detect", files={"image": ("grey.png", png_bytes(640, 480), "image/png")})
    assert r.status_code == 201
    rep = r.json()
    assert rep["latitude"] is None and rep["num_detections"] == 0 and rep["overall_severity"] is None
    assert rep["explanation_image_url"]  # EigenCAM overview is still produced


# ------------------------------------------------------------------ deployed-model freeze
def test_backend_default_model_matches_config(monkeypatch):
    """The backend must serve exactly the model configured in ml/configs/config.yaml (frozen: final YOLO11s)."""
    monkeypatch.delenv("MODEL_PATH", raising=False)
    from app.config import REPO_ROOT, Settings
    from roaddamage.config import load_config

    configured = load_config()["model"]["default_weights"]
    assert configured == "models/yolo11s_rdd_expanded640.pt"  # promoted 11 Dec 2026; previous: models/yolo11n_rdd_full640.pt
    assert Settings(_env_file=None).model_file == REPO_ROOT / configured
