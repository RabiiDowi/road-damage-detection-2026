"""Final application: calibrated + raw confidence in reports, fingerprint-checked performance endpoint,
schema migration of older databases and the single-URL web interface."""
from __future__ import annotations

import hashlib
import json
import sqlite3

import pytest

from conftest import DEFAULT_WEIGHTS, REPO


def test_detect_returns_calibrated_and_raw_confidence(client_with_model, road_image_bytes):
    r = client_with_model.post("/api/detect", files={"image": ("road.jpg", road_image_bytes, "image/jpeg")})
    assert r.status_code == 201, r.text
    rep = r.json()
    info = client_with_model.get("/api/model").json()
    for d in rep["detections"]:
        assert d["raw_confidence"] is not None and 0 < d["raw_confidence"] <= 1
        if info["calibrated"]:
            assert d["raw_confidence"] >= min(info["class_thresholds"].values()) - 1e-6
        assert d["needs_verification"] == (d["confidence"] < 0.5)
    again = client_with_model.get(f"/api/reports/{rep['id']}").json()   # persisted, not only in the response
    assert [d["raw_confidence"] for d in again["detections"]] == [d["raw_confidence"] for d in rep["detections"]]


def test_model_fingerprint_and_performance_endpoint(client_with_model):
    info = client_with_model.get("/api/model").json()
    assert info["sha256"] == hashlib.sha256(DEFAULT_WEIGHTS.read_bytes()).hexdigest()
    p = client_with_model.get("/api/performance").json()
    ev = REPO / "outputs/evaluation/final_model/final_evaluation.json"
    if not ev.exists():
        assert p["available"] is False
        return
    stored = json.loads(ev.read_text())
    assert p["available"] is (stored["weights_sha256"] == info["sha256"])
    if p["available"]:   # the page shows exactly the stored measured numbers
        overall = next(r for r in p["pooled"]["rows"] if r["class"] == "overall")
        assert overall["F1"] == stored["pooled_CI_Japan_US"]["final_operating_point"]["overall"]["F1"]
        assert p["model"]["calibration_verified"] is True


def test_old_database_gets_raw_confidence_column(tmp_path):
    db = tmp_path / "old.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE detections (id INTEGER PRIMARY KEY, report_id INTEGER, confidence FLOAT)")
    con.commit(); con.close()
    from app.database.session import init_engine
    init_engine(f"sqlite:///{db}")
    cols = {r[1] for r in sqlite3.connect(db).execute("PRAGMA table_info(detections)")}
    assert "raw_confidence" in cols


def test_web_interface_served_from_backend(client_with_model):
    if not (REPO / "frontend/dist/index.html").exists():
        pytest.skip("frontend not built")
    for path in ("/", "/analyze", "/history", "/performance", "/reports/1"):
        r = client_with_model.get(path)
        assert r.status_code == 200 and "<div id=\"root\">" in r.text, path
    assert client_with_model.get("/api/does-not-exist").status_code == 404
    assert client_with_model.get("/health").json()["model_loaded"] is True
