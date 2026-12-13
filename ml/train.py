"""Fine-tune a COCO-pretrained Ultralytics YOLO detector on the prepared RDD2022 subset.

Transfer learning: the backbone/neck start from COCO weights; the detection
head is re-initialised for our classes and the whole network is fine-tuned.

Usage:
    python ml/train.py --model yolo11n                 # uses config defaults
    python ml/train.py --model yolo11s --epochs 30 --batch 8
    python ml/train.py --model yolo11n --fraction 0.1 --epochs 1   # quick smoke test

The best checkpoint is copied to models/<model>_rdd.pt and a JSON summary is
written to outputs/evaluation/training_<model>.json.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from roaddamage.config import load_config, resolve_device, resolve_path  # noqa: E402


def main() -> None:
    cfg = load_config()
    tcfg = cfg["training"]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="yolo11n", help=f"one of {list(cfg['model']['candidates'])} or a .pt path")
    ap.add_argument("--epochs", type=int, default=tcfg["epochs"])
    ap.add_argument("--imgsz", type=int, default=tcfg["imgsz"])
    ap.add_argument("--batch", type=int, default=tcfg["batch"])
    ap.add_argument("--device", default=tcfg["device"])
    ap.add_argument("--fraction", type=float, default=1.0, help="fraction of the training set to use")
    ap.add_argument("--name", default=None, help="run name (default: <model>_rdd)")
    ap.add_argument("--resume", action="store_true", help="resume the interrupted run with the same name")
    args = ap.parse_args()

    data_yaml = resolve_path(cfg["paths"]["processed_data"]) / "data.yaml"
    if not data_yaml.exists():
        raise SystemExit(f"{data_yaml} not found. Run ml/download_dataset.py and ml/prepare_dataset.py first.")

    from ultralytics import YOLO

    pretrained = cfg["model"]["candidates"].get(args.model, args.model)
    name = args.name or f"{Path(args.model).stem}{tcfg.get('run_suffix', '_rdd')}"
    runs_dir = resolve_path(cfg["paths"]["runs_dir"])
    device = resolve_device(args.device)
    amp = tcfg.get("amp", "auto")
    amp = (device not in ("mps", "cpu")) if amp == "auto" else bool(amp)

    if args.resume:
        last = runs_dir / name / "weights" / "last.pt"
        model = YOLO(str(last))
        t0 = time.time()
        results = model.train(resume=True)
    else:
        # COCO-pretrained checkpoints are downloaded by Ultralytics on first use into models/
        weights_path = resolve_path(cfg["paths"]["models_dir"]) / pretrained
        model = YOLO(str(weights_path) if weights_path.exists() else pretrained)
        if not weights_path.exists() and Path(pretrained).exists():
            shutil.move(pretrained, weights_path)
        t0 = time.time()
        results = model.train(
            data=str(data_yaml), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=device,
            workers=tcfg["workers"], patience=tcfg["patience"], optimizer=tcfg["optimizer"], cos_lr=tcfg["cos_lr"],
            close_mosaic=tcfg["close_mosaic"], amp=amp, fraction=args.fraction, seed=cfg["dataset"]["seed"],
            deterministic=False, project=str(runs_dir), name=name, exist_ok=True, plots=True, verbose=True,
        )
    elapsed = time.time() - t0

    save_dir = Path(results.save_dir) if results is not None else runs_dir / name
    best = save_dir / "weights" / "best.pt"
    target = resolve_path(cfg["paths"]["models_dir"]) / f"{name}.pt"
    shutil.copy2(best, target)
    # Ultralytics logs cumulative wall time per epoch (for a --resume run it restarts at the resume point)
    results_csv = save_dir / "results.csv"
    if results_csv.exists():
        import pandas as pd

        elapsed = float(pd.read_csv(results_csv)["time"].iloc[-1]) if not args.resume else elapsed

    summary = {"model": args.model, "pretrained": pretrained, "run_dir": str(save_dir), "weights": str(target),
               "epochs_requested": args.epochs, "imgsz": args.imgsz, "batch": args.batch, "device": device, "amp": amp,
               "fraction": args.fraction, "train_time_min": round(elapsed / 60, 1),
               "final_metrics": {k: round(float(v), 4) for k, v in (results.results_dict.items()
                                                                    if results is not None else [])}}
    out = resolve_path(cfg["paths"]["evaluation_dir"]) / f"training_{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"\nBest weights copied to {target}")


if __name__ == "__main__":
    main()
