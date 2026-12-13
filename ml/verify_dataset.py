"""Verify the integrity of the prepared YOLO dataset.

Checks: every image is readable and has a label file (and vice versa), each
label line has 5 fields, class ids are valid, normalised coordinates lie in
[0, 1] with positive width/height, no duplicate file names across splits.
Also renders a few images with their ground-truth boxes for visual checking.

Exit code is non-zero if any error is found.

Usage:
    python ml/verify_dataset.py [--samples 8]
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import cv2
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from roaddamage.config import load_config, resolve_path  # noqa: E402
from roaddamage.visualization import draw_boxes  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def main() -> int:
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=8, help="number of GT visualisations to save")
    args = ap.parse_args()

    root = resolve_path(cfg["paths"]["processed_data"])
    data = yaml.safe_load((root / "data.yaml").read_text())
    names = data["names"]
    errors: list[str] = []
    seen: Counter = Counter()
    vis_dir = resolve_path(cfg["paths"]["evaluation_dir"]) / "dataset_samples"
    vis_dir.mkdir(parents=True, exist_ok=True)
    saved = 0

    for split in ("train", "val", "test"):
        img_dir, lbl_dir = root / "images" / split, root / "labels" / split
        imgs = {p.stem: p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT}
        lbls = {p.stem: p for p in lbl_dir.glob("*.txt")}
        seen.update(imgs.keys())
        for stem in set(imgs) - set(lbls):
            errors.append(f"[{split}] image without label: {stem}")
        for stem in set(lbls) - set(imgs):
            errors.append(f"[{split}] label without image: {stem}")
        counts: Counter = Counter()
        for stem, lp in lbls.items():
            boxes = []
            for ln, line in enumerate(lp.read_text().splitlines(), 1):
                parts = line.split()
                if len(parts) != 5:
                    errors.append(f"[{split}] {lp.name}:{ln} expected 5 fields, got {len(parts)}")
                    continue
                c, *xywh = parts
                if not c.isdigit() or int(c) not in names:
                    errors.append(f"[{split}] {lp.name}:{ln} invalid class id {c}")
                    continue
                cx, cy, w, h = map(float, xywh)
                if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < w <= 1 and 0 < h <= 1):
                    errors.append(f"[{split}] {lp.name}:{ln} coordinates out of range {xywh}")
                counts[names[int(c)]] += 1
                boxes.append((int(c), cx, cy, w, h))
            if stem in imgs:
                img = cv2.imread(str(imgs[stem]))
                if img is None:
                    errors.append(f"[{split}] unreadable image {imgs[stem].name}")
                elif saved < args.samples and boxes and split == "train":
                    H, W = img.shape[:2]
                    dets = [{"class_name": names[c], "confidence": None,
                             "bbox": [(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H]}
                            for c, cx, cy, w, h in boxes]
                    cv2.imwrite(str(vis_dir / f"gt_{stem}.jpg"), draw_boxes(img, dets))
                    saved += 1
        print(f"{split:5s}: {len(imgs):5d} images, {sum(counts.values()):5d} boxes  {dict(counts)}")

    dups = [k for k, v in seen.items() if v > 1]
    errors += [f"duplicate image across splits: {d}" for d in dups]
    print(f"Ground-truth visualisations: {vis_dir} ({saved} images)")
    if errors:
        print(f"\n{len(errors)} problem(s) found:")
        for e in errors[:50]:
            print("  -", e)
        return 1
    print("\nDataset OK: no integrity problems found.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
