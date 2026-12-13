"""Drawing helpers for detections and heatmap overlays (OpenCV, BGR images)."""
from __future__ import annotations

from typing import Iterable

import cv2
import numpy as np

# BGR colours per class (fallback colour for unknown classes)
CLASS_COLORS = {
    "pothole": (40, 40, 230),
    "alligator_crack": (0, 140, 255),
    "longitudinal_crack": (230, 160, 30),
    "transverse_crack": (200, 80, 200),
    "crack": (230, 160, 30),
}
SEVERITY_COLORS = {"Low": (80, 175, 76), "Medium": (0, 165, 255), "High": (54, 67, 244)}
DEFAULT_COLOR = (0, 220, 220)

_COLORMAPS = {"jet": cv2.COLORMAP_JET, "turbo": cv2.COLORMAP_TURBO, "inferno": cv2.COLORMAP_INFERNO,
              "viridis": cv2.COLORMAP_VIRIDIS}


def pretty(name: str) -> str:
    return name.replace("_", " ").title()


def _label(img: np.ndarray, text: str, x: int, y: int, color: tuple, scale: float) -> None:
    thick = max(1, int(round(scale * 2)))
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    y_top = y - th - base - 4
    if y_top < 0:  # put the label inside the box if it would leave the image
        y_top = y
    cv2.rectangle(img, (x, y_top), (x + tw + 6, y_top + th + base + 4), color, -1)
    cv2.putText(img, text, (x + 3, y_top + th + 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick,
                cv2.LINE_AA)


def draw_boxes(image: np.ndarray, detections: Iterable[dict], show_severity: bool = False) -> np.ndarray:
    """Draw labelled boxes. Each detection: {class_name, confidence, bbox:[x1,y1,x2,y2], severity?}."""
    out = image.copy()
    h, w = out.shape[:2]
    scale = max(0.45, min(w, h) / 1100)
    thick = max(2, int(round(min(w, h) / 300)))
    for i, d in enumerate(detections, 1):
        x1, y1, x2, y2 = (int(round(v)) for v in d["bbox"])
        color = CLASS_COLORS.get(d["class_name"], DEFAULT_COLOR)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)
        text = pretty(d["class_name"])
        if d.get("confidence") is not None:
            text += f" {d['confidence'] * 100:.0f}%"
        if show_severity and d.get("severity"):
            text += f" | {d['severity']}"
        if d.get("index") is not None or show_severity:
            text = f"#{d.get('index', i)} " + text
        _label(out, text, x1, y1, color, scale)
    return out


def colorize(heatmap: np.ndarray, colormap: str = "jet") -> np.ndarray:
    hm = np.clip(heatmap, 0, 1)
    return cv2.applyColorMap((hm * 255).astype(np.uint8), _COLORMAPS.get(colormap, cv2.COLORMAP_JET))


def overlay_heatmap(image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45, colormap: str = "jet") -> np.ndarray:
    """Blend a [0,1] heatmap (H x W, same size as image) onto a BGR image.

    The blend weight is modulated by the heatmap value so that low-importance
    regions keep the original image visible.
    """
    if heatmap.shape[:2] != image.shape[:2]:
        heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
    color = colorize(heatmap, colormap).astype(np.float32)
    a = (alpha * np.clip(heatmap, 0, 1) ** 0.5)[..., None]
    out = image.astype(np.float32) * (1 - a) + color * a
    return np.clip(out, 0, 255).astype(np.uint8)


def side_by_side(images: list[np.ndarray], titles: list[str] | None = None, height: int = 360) -> np.ndarray:
    """Concatenate images horizontally at a common height, with optional titles."""
    tiles = []
    for i, im in enumerate(images):
        r = height / im.shape[0]
        t = cv2.resize(im, (int(im.shape[1] * r), height))
        if titles:
            bar = np.full((32, t.shape[1], 3), 255, np.uint8)
            cv2.putText(bar, titles[i], (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (30, 30, 30), 2, cv2.LINE_AA)
            t = np.vstack([bar, t])
        tiles.append(t)
        tiles.append(np.full((tiles[-1].shape[0], 6, 3), 255, np.uint8))
    return np.hstack(tiles[:-1])
