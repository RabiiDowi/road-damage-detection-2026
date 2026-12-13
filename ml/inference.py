"""Run the full analysis pipeline on one image or a folder of images.

For each image this writes:
  outputs/predictions/<stem>_detection.jpg     boxes + class + confidence + severity
  outputs/explanations/<stem>_explanation.jpg  heatmap overlay (all detections)
  outputs/explanations/per_detection/<stem>_det<k>.jpg  one heatmap per detection
  outputs/predictions/<stem>_panel.jpg         original | detection | explanation
  outputs/predictions/<stem>.json              structured result

Usage:
    python ml/inference.py --source path/to/image.jpg
    python ml/inference.py --source data/processed/rdd_subset/images/test --limit 10
    python ml/inference.py --source img.jpg --weights models/yolo11s_rdd.pt --xai-method eigencam
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from roaddamage.config import load_config, resolve_path  # noqa: E402
from roaddamage.detector import ModelNotAvailableError  # noqa: E402
from roaddamage.pipeline import RoadDamageAnalyzer  # noqa: E402
from roaddamage.visualization import pretty, side_by_side  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main() -> int:
    logging.basicConfig(level=logging.WARNING)
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, type=Path)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--conf", type=float, default=None)
    ap.add_argument("--xai-method", choices=["gradcam", "eigencam"], default=None)
    ap.add_argument("--no-explain", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    src = args.source
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_EXT) if src.is_dir() else [src]
    files = files[: args.limit] if args.limit else files
    if not files:
        print(f"No images found at {src}")
        return 1

    try:
        analyzer = RoadDamageAnalyzer(args.weights, explain=not args.no_explain, xai_method=args.xai_method,
                                      conf=args.conf)
    except ModelNotAvailableError as exc:
        print(f"ERROR: {exc}")
        return 2

    pred_dir = resolve_path(cfg["paths"]["predictions_dir"])
    xai_dir = resolve_path(cfg["paths"]["explanations_dir"])
    for f in files:
        img = cv2.imread(str(f))
        if img is None:
            print(f"Skipping unreadable image {f}")
            continue
        res = analyzer.analyze(img)
        stem = f.stem
        paths = analyzer.save_images(res, pred_dir / f"{stem}_detection.jpg",
                                     xai_dir / f"{stem}_explanation.jpg", xai_dir / "per_detection", stem)
        panels = [img, res.annotated] + ([res.explanation] if res.explanation is not None else [])
        titles = ["Original", "Detection", f"Explanation ({res.explanation_method})"][: len(panels)]
        cv2.imwrite(str(pred_dir / f"{stem}_panel.jpg"), side_by_side(panels, titles))
        out = {"image": str(f), **res.summary(),
               "outputs": {k: (str(v) if not isinstance(v, list) else [str(x) for x in v]) for k, v in paths.items()}}
        (pred_dir / f"{stem}.json").write_text(json.dumps(out, indent=2))

        print(f"\n=== {f.name}  ({len(res.detections)} detection(s), {res.timings_ms}) ===")
        for d in res.detections:
            print(f"  #{d['index']} {pretty(d['class_name'])}  confidence {d['confidence']:.2f}  "
                  f"bbox {d['bbox']}  severity {d['severity']}"
                  + ("  [needs verification]" if d["severity_details"]["needs_verification"] else ""))
            print(f"     Suggested maintenance action: {d['recommendation']['action']} "
                  f"(priority: {d['recommendation']['priority']})")
            if "explanation" in d:
                e = d["explanation"]
                print(f"     XAI: {e['method']}, heatmap mass inside box {e['energy_in_box']:.0%}")
        if not res.detections:
            print("  No road damage detected above the confidence threshold.")
    print(f"\nOutputs written to {pred_dir} and {xai_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
