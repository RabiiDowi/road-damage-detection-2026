"""Test fixtures: each app instance gets its own temporary database and storage directory."""
from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

REPO = Path(__file__).resolve().parents[2]
from roaddamage.config import load_config  # noqa: E402

DEFAULT_WEIGHTS = REPO / load_config()["model"]["default_weights"]  # the deployed model
TEST_IMAGES = REPO / "data" / "processed" / "rdd_subset" / "images" / "test"
SAMPLE_INPUTS = REPO / "outputs" / "samples" / "inputs"


def sample_image() -> Path | None:
    for d in (SAMPLE_INPUTS, TEST_IMAGES):
        if d.exists():
            imgs = sorted(d.glob("*.jpg"))
            if imgs:
                return imgs[0]
    return None


def make_client(monkeypatch, tmp_path: Path, model_path: Path) -> TestClient:
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path / "storage"))
    from app.config import get_settings

    get_settings.cache_clear()
    from app.main import create_app

    return TestClient(create_app())


@pytest.fixture
def client_no_model(monkeypatch, tmp_path):
    with make_client(monkeypatch, tmp_path, tmp_path / "does_not_exist.pt") as c:
        yield c


@pytest.fixture(scope="module")
def client_with_model(tmp_path_factory):
    if not DEFAULT_WEIGHTS.exists():
        pytest.skip(f"trained weights not found at {DEFAULT_WEIGHTS}")
    mp = pytest.MonkeyPatch()
    tmp = tmp_path_factory.mktemp("app")
    with make_client(mp, tmp, DEFAULT_WEIGHTS) as c:
        c.storage = tmp / "storage"
        yield c
    mp.undo()


@pytest.fixture
def road_image_bytes() -> bytes:
    p = sample_image()
    if p is None:
        pytest.skip("no sample road image available (prepare the dataset first)")
    return p.read_bytes()
