"""Build the dataset for the `full640` improvement experiment WITHOUT touching the baseline.

Design (see ml/experiments/full640/README.md):

* val and test are the baseline's exact images and labels (copied byte-for-byte from
  ``data/processed/rdd_subset``), so the comparison with the baseline is fair.
* Leakage guard: every RDD image in the same group of consecutive frames
  (``prepare_dataset.GROUP_SIZE``) as a baseline val/test image is excluded from training.
* train = all baseline train images + every remaining *positive* image from the
  downloaded Czech/India pool + extra background images up to the baseline's 10 % share.
* Class imbalance: repeat-factor sampling (Gupta et al., LVIS, CVPR 2019). For each class c
  with image frequency f_c, r_c = max(1, sqrt(t / f_c)); an image's factor is the max over
  its classes; stochastic rounding (seeded) gives an integer repeat count. Repeated images
  are listed several times in ``train.txt`` (Ultralytics keeps duplicates), so every epoch
  sees rare-class images more often while mosaic/flip/HSV augmentation varies each copy.

Usage:
    python ml/prepare_experiment_dataset.py [--rfs-threshold 0.5]   # deployed config -> data/processed/rdd_full640
    (identical to running it with ROADDAMAGE_CONFIG_DIR=ml/experiments/full640)
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_dataset import GROUP_SIZE, collect, to_yolo  # noqa: E402
from roaddamage.config import REPO_ROOT, load_config, resolve_path  # noqa: E402

log = logging.getLogger("prepare_experiment")
BASELINE = REPO_ROOT / "data" / "processed" / "rdd_subset"


def group_key(country: str, stem: str) -> tuple:
    digits = "".join(ch for ch in stem if ch.isdigit())
    return country, (int(digits) if digits else hash(stem)) // GROUP_SIZE


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config()
    d = cfg["dataset"]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rfs-threshold", type=float, default=0.5, help="repeat-factor threshold t (0 disables)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    out = resolve_path(cfg["paths"]["processed_data"])
    if out.resolve() == BASELINE.resolve():
        raise SystemExit("Refusing to write into the baseline dataset (data/processed/rdd_subset).")
    if out.exists():
        if not args.overwrite:
            raise SystemExit(f"{out} exists. Use --overwrite to rebuild.")
        shutil.rmtree(out)
    classes = d["classes"]
    rng = random.Random(d["seed"])

    manifest = list(csv.DictReader(open(BASELINE / "manifest.csv")))
    base_split = {r["image"]: r["split"] for r in manifest}
    blocked = {group_key(r["country"], Path(r["image"]).stem) for r in manifest if r["split"] in ("val", "test")}

    samples = collect(resolve_path(cfg["paths"]["raw_data"]), d["countries"], d["class_map"], d["min_box_size_px"])
    base_train = [s for s in samples if base_split.get(s.image.name) == "train"]
    pool = [s for s in samples if s.image.name not in base_split and group_key(s.country, s.image.stem) not in blocked]
    excluded = sum(1 for s in samples if s.image.name not in base_split) - len(pool)
    new_pos = [s for s in pool if s.boxes]
    n_pos = sum(bool(s.boxes) for s in base_train) + len(new_pos)
    n_bg_target = round(n_pos * d["background_fraction"] / (1 - d["background_fraction"]))
    n_bg_extra = max(0, n_bg_target - sum(not s.boxes for s in base_train))
    new_bg = rng.sample([s for s in pool if not s.boxes], n_bg_extra)
    train = base_train + new_pos + new_bg
    log.info("train: %d baseline + %d new positive + %d new background (excluded %d leakage-risk images)",
             len(base_train), len(new_pos), len(new_bg), excluded)

    # ---- val/test: exact copies of the baseline ----
    for split in ("val", "test"):
        for sub in ("images", "labels"):
            shutil.copytree(BASELINE / sub / split, out / sub / split)

    # ---- train ----
    img_dir, lbl_dir = out / "images" / "train", out / "labels" / "train"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)
    for s in train:
        shutil.copy2(s.image, img_dir / s.image.name)
        (lbl_dir / f"{s.image.stem}.txt").write_text(to_yolo(s, classes))

    # ---- repeat-factor sampling ----
    freq = Counter(c for s in train for c in s.classes)
    r_cls = {c: (max(1.0, math.sqrt(args.rfs_threshold / (freq[c] / len(train)))) if args.rfs_threshold > 0 else 1.0)
             for c in classes}
    lines, reps = [], Counter()
    for s in train:
        r = max([r_cls[c] for c in s.classes], default=1.0)
        k = int(math.floor(r)) + (1 if rng.random() < r - math.floor(r) else 0)
        lines += [f"./images/train/{s.image.name}"] * k
        reps[k] += 1
    rng.shuffle(lines)
    (out / "train.txt").write_text("\n".join(lines) + "\n")

    times = Counter(lines)
    eff_inst = Counter()
    for s in train:
        n = times[f"./images/train/{s.image.name}"]
        for b in s.boxes:
            eff_inst[b.cls] += n

    (out / "data.yaml").write_text(yaml.safe_dump(
        {"path": str(out), "train": "train.txt", "val": "images/val", "test": "images/test",
         "names": {i: c for i, c in enumerate(classes)}}, sort_keys=False))
    with open(out / "manifest.csv", "w") as fh:
        fh.write("split,country,image,width,height,n_boxes,classes,repeats\n")
        for s in train:
            fh.write(f"train,{s.country},{s.image.name},{s.width},{s.height},{len(s.boxes)},"
                     f"{'|'.join(sorted(s.classes))},{times[f'./images/train/{s.image.name}']}\n")
        for r in manifest:
            if r["split"] in ("val", "test"):
                fh.write(f"{r['split']},{r['country']},{r['image']},{r['width']},{r['height']},"
                         f"{r['n_boxes']},{r['classes']},1\n")
    base_stats = json.loads((BASELINE / "stats.json").read_text())
    stats = {
        "experiment": "full640", "classes": classes, "group_size": GROUP_SIZE, "source_images": len(samples),
        "excluded_leakage_risk_images": excluded, "rfs_threshold": args.rfs_threshold,
        "rfs_class_factor": {c: round(v, 3) for c, v in r_cls.items()},
        "rfs_image_repeat_histogram": dict(sorted(reps.items())),
        "splits": {
            "train": {
                "images": len(train), "baseline_images": len(base_train), "new_positive_images": len(new_pos),
                "new_background_images": len(new_bg), "background_images": sum(not s.boxes for s in train),
                "instances": {c: sum(b.cls == c for s in train for b in s.boxes) for c in classes},
                "images_with_class": {c: freq.get(c, 0) for c in classes},
                "epoch_samples_after_rfs": len(lines),
                "instances_per_epoch_after_rfs": {c: eff_inst.get(c, 0) for c in classes},
                "countries": dict(Counter(s.country for s in train)),
            },
            "val": base_stats["splits"]["val"], "test": base_stats["splits"]["test"],
        },
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    log.info("Wrote %s\n%s", out / "data.yaml", json.dumps(stats["splits"]["train"], indent=1))
    log.info("RFS class factors: %s | repeat histogram: %s", stats["rfs_class_factor"], stats["rfs_image_repeat_histogram"])


if __name__ == "__main__":
    main()
