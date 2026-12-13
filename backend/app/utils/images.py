"""Upload validation and decoding."""
from __future__ import annotations

import cv2
import numpy as np

ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MIN_SIDE = 32
MAX_SIDE = 8000


class InvalidImageError(ValueError):
    pass


def validate_and_decode(data: bytes, filename: str | None, content_type: str | None, max_bytes: int) -> np.ndarray:
    if not data:
        raise InvalidImageError("Empty file.")
    if len(data) > max_bytes:
        raise InvalidImageError(f"File too large ({len(data) / 1e6:.1f} MB > {max_bytes / 1e6:.0f} MB).")
    ext = ("." + filename.rsplit(".", 1)[-1].lower()) if filename and "." in filename else ""
    if content_type not in ALLOWED_CONTENT_TYPES and ext not in ALLOWED_EXTENSIONS:
        raise InvalidImageError(f"Unsupported file type '{content_type or ext}'. Use JPEG, PNG, WEBP or BMP.")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise InvalidImageError("The file could not be decoded as an image.")
    h, w = img.shape[:2]
    if min(h, w) < MIN_SIDE or max(h, w) > MAX_SIDE:
        raise InvalidImageError(f"Image size {w}x{h} is outside the supported range ({MIN_SIDE}-{MAX_SIDE} px).")
    return img


def validate_coordinates(lat: float | None, lon: float | None) -> None:
    if (lat is None) != (lon is None):
        raise InvalidImageError("Provide both latitude and longitude, or neither.")
    if lat is not None and not -90 <= lat <= 90:
        raise InvalidImageError("Latitude must be between -90 and 90.")
    if lon is not None and not -180 <= lon <= 180:
        raise InvalidImageError("Longitude must be between -180 and 180.")
