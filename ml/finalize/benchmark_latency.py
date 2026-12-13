"""Inference latency, model size and full application processing time (final vs deployed model).

Measured on this machine (Apple M1, 8 GB) with nothing else running:
1. Model inference: RoadDamageDetector.predict (letterbox + forward + NMS + post-processing).
2. Full analysis pipeline: RoadDamageAnalyzer.analyze (detection + severity/recommendation rules +
   per-detection HiResCAM explanations + rendering).
3. Full application request: POST /api/detect through the FastAPI app (upload, decode, analysis,
   saving annotated/explanation images, database write), via the in-process TestClient.
Images: 60 held-out test images (20 Czech+India, 20 Japan, 20 US), fixed seed. 5 warm-up runs.

Usage: python ml/finalize/benchmark_latency.py
"""
from __future__ import annotations

import json
import os
import random
import statistics as st
import sys
import tempfile
import time
from pathlib import Path

import cv2

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "ml")); sys.path.insert(0, str(REPO / "ml/kaggle")); sys.path.insert(0, str(REPO / "backend"))
from analyze_session import img_path, list_path  # noqa: E402
from roaddamage.detector import RoadDamageDetector  # noqa: E402
from roaddamage.pipeline import RoadDamageAnalyzer  # noqa: E402

MODELS = {"final (YOLO11s expanded640)": REPO / "models/yolo11s_rdd_expanded640.pt",
          "deployed (YOLO11n full640)": REPO / "models/yolo11n_rdd_full640.pt"}
OUT = REPO / "outputs/evaluation/final_model/latency.json"


def images():
    rnd = random.Random(0); out = []
    for t in ["test_ci", "test_japan", "test_us"]:
        names = [x.strip() for x in list_path(t).read_text().splitlines() if x.strip()]
        out += rnd.sample(names, 20)
    return [img_path(n) for n in out]


def stats(ms):
    s = sorted(ms)
    return {"n": len(ms), "mean_ms": round(st.mean(ms), 1), "median_ms": round(st.median(ms), 1),
            "p90_ms": round(s[int(0.9 * (len(s) - 1))], 1), "throughput_img_s": round(1000 / st.mean(ms), 2)}


def timed(fn, imgs, warm=5):
    for im in imgs[:warm]:
        fn(im)
    ms = []
    for im in imgs:
        t0 = time.perf_counter(); fn(im); ms.append((time.perf_counter() - t0) * 1000)
    return stats(ms)


def main():
    paths = images(); imgs = [cv2.imread(str(p)) for p in paths]
    res = {"machine": "Apple M1, 8 GB RAM", "images": [p.name for p in paths], "models": {}}
    for label, w in MODELS.items():
        r = {"file_mb": round(w.stat().st_size / 1e6, 2)}
        for dev in ["mps", "cpu"]:
            det = RoadDamageDetector(w, device=dev)
            if dev == "mps":
                from ultralytics.utils.torch_utils import get_flops
                r.update({"parameters_M": round(sum(p.numel() for p in det.model.model.parameters()) / 1e6, 2),
                          "GFLOPs_640": round(float(get_flops(det.model.model, 640)), 1)})
            r[f"inference_{dev}"] = timed(lambda im: det.predict(im), imgs)
            print(label, dev, r[f"inference_{dev}"], flush=True)
        an = RoadDamageAnalyzer(w, explain=True)
        r["pipeline_with_xai_mps"] = timed(lambda im: an.analyze(im), imgs)
        ndet = [len(an.analyze(im).detections) for im in imgs[:20]]
        r["mean_detections_per_image"] = round(st.mean(ndet), 2)
        print(label, "pipeline", r["pipeline_with_xai_mps"], flush=True)
        an_noxai = RoadDamageAnalyzer(w, explain=False)
        r["pipeline_without_xai_mps"] = timed(lambda im: an_noxai.analyze(im), imgs)
        # full HTTP request through the application
        tmp = Path(tempfile.mkdtemp())
        os.environ.update({"MODEL_PATH": str(w), "DATABASE_URL": f"sqlite:///{tmp / 'b.db'}", "STORAGE_DIR": str(tmp / "s")})
        from app.config import get_settings
        get_settings.cache_clear()
        from app.main import create_app
        from fastapi.testclient import TestClient
        with TestClient(create_app()) as c:
            def post(p):
                with open(p, "rb") as fh:
                    rr = c.post("/api/detect", files={"image": (p.name, fh, "image/jpeg")})
                assert rr.status_code == 201, rr.text[:300]
            r["api_request_end_to_end"] = timed(post, paths)
        print(label, "api", r["api_request_end_to_end"], flush=True)
        res["models"][label] = r
    OUT.parent.mkdir(parents=True, exist_ok=True); OUT.write_text(json.dumps(res, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
