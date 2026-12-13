"""Populate the app with demo reports by sending real test-split images through the real API.

Images come only from the HELD-OUT test sets (never used for training, model selection or calibration):
Czech+India, Japan and United States test images, and China MotorBike images from a country the model
has never seen. RDD2022 images carry no GPS position, so each image gets an ILLUSTRATIVE coordinate
(random point near a city in its source country). These are demo locations, not where the photos were
taken. Predictions are produced by the real deployed model through the real API; nothing is fabricated.

Usage (backend must be running):
    .venv/bin/python backend/scripts/seed_demo.py --per-set 4 [--api http://localhost:8000]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import urllib.request
import uuid
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CITIES = {"Czech": [(50.0755, 14.4378), (49.1951, 16.6068)], "India": [(28.6139, 77.2090), (19.0760, 72.8777)],
          "Japan": [(35.6762, 139.6503), (34.6937, 135.5023)], "United_States": [(40.7128, -74.0060), (37.7749, -122.4194)],
          "China_MotorBike": [(31.2304, 121.4737), (22.5431, 114.0579)]}
TEST_SETS = ["test_ci", "test_japan", "test_us", "test_unseen_cm"]


def post_image(api: str, path: Path, lat: float, lon: float) -> dict:
    boundary = uuid.uuid4().hex
    parts = []
    for name, val in (("latitude", f"{lat:.6f}"), ("longitude", f"{lon:.6f}")):
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{val}\r\n'.encode())
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="{path.name}"\r\n'
                 f"Content-Type: image/jpeg\r\n\r\n".encode() + path.read_bytes() + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    req = urllib.request.Request(f"{api}/api/detect", data=b"".join(parts), method="POST",
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--per-set", type=int, default=4, help="damaged images per held-out test set")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    sys.path.insert(0, str(REPO / "ml" / "kaggle"))
    from analyze_session import img_path, lbl_path, list_path  # noqa: E402

    for t in TEST_SETS:
        names = [x.strip() for x in list_path(t).read_text().splitlines() if x.strip()]
        damaged = [n for n in names if lbl_path(n).exists() and lbl_path(n).read_text().strip()]
        for name in rng.sample(damaged, min(args.per_set, len(damaged))):
            country = name.rsplit("_", 1)[0]
            clat, clon = rng.choice(CITIES.get(country, [(0.0, 0.0)]))
            lat, lon = clat + rng.uniform(-0.06, 0.06), clon + rng.uniform(-0.09, 0.09)
            rep = post_image(args.api, img_path(name), lat, lon)
            dets = ", ".join(f"{d['damage_type']} {d['confidence']:.2f} {d['severity']}" for d in rep["detections"]) or "none"
            print(f"[{t}] report #{rep['id']:3d} {name:26s} ({lat:.4f}, {lon:.4f}) -> {dets}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
