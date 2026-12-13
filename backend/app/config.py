"""Backend settings (environment variables / .env in the repository root)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


def _default_model_path() -> str:
    """Single source of truth for the deployed model: ml/configs/config.yaml -> model.default_weights."""
    try:
        from roaddamage.config import load_config

        return load_config()["model"]["default_weights"]
    except Exception:  # config unreadable: fall back to the documented default
        return "models/yolo11s_rdd_expanded640.pt"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=REPO_ROOT / ".env", env_file_encoding="utf-8", extra="ignore",
                                      protected_namespaces=())

    model_path: str = Field(default_factory=_default_model_path)  # override with MODEL_PATH
    xai_method: str = "gradcam"
    database_url: str = "sqlite:///backend/storage/road_damage.db"
    storage_dir: str = "backend/storage"
    max_upload_mb: float = 15
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    load_model_on_startup: bool = True
    log_level: str = "INFO"

    def path(self, p: str) -> Path:
        q = Path(p)
        return q if q.is_absolute() else REPO_ROOT / q

    @property
    def model_file(self) -> Path:
        return self.path(self.model_path)

    @property
    def storage_path(self) -> Path:
        return self.path(self.storage_dir)

    @property
    def sqlalchemy_url(self) -> str:
        prefix = "sqlite:///"
        if self.database_url.startswith(prefix) and not self.database_url.startswith(prefix + "/"):
            return prefix + str(self.path(self.database_url[len(prefix):]))
        return self.database_url

    @property
    def cors_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
