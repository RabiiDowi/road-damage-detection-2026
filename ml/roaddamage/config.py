"""Configuration loading and path helpers shared by the ML scripts and the backend."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

# ml/roaddamage/config.py -> repository root is two levels above ml/
REPO_ROOT = Path(os.environ.get("ROADDAMAGE_ROOT", Path(__file__).resolve().parents[2]))
CONFIG_DIR = Path(os.environ.get("ROADDAMAGE_CONFIG_DIR", REPO_ROOT / "ml" / "configs"))


def _load_yaml(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


@lru_cache(maxsize=None)
def load_config(name: str = "config.yaml") -> dict[str, Any]:
    """Load a YAML file from the config directory (cached)."""
    path = Path(name)
    if not path.is_absolute():
        path = CONFIG_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    return _load_yaml(path)


def resolve_path(p: str | Path) -> Path:
    """Resolve a path from the config relative to the repository root."""
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


def resolve_device(device: str | None = "auto") -> str:
    """Pick the best available torch device when `device` is 'auto'."""
    if device and device != "auto":
        return device
    import torch

    if torch.cuda.is_available():
        return "0"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
