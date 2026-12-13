"""Convert RDD2022 Pascal-VOC annotations into a YOLO-format training subset.

Steps
-----
1. Parse every ``train/annotations/xmls/*.xml`` of the selected countries
   (RDD2022 test images have no public labels, so we split the train set).
2. Map RDD label codes to project classes with ``dataset.class_map``; drop
   unmapped labels, degenerate boxes and boxes smaller than ``min_box_size_px``.
3. Select a subset of ``max_images`` images. Positive images are drawn with
   probability proportional to the inverse frequency of their rarest class,
   so that rare classes (usually potholes) are not crowded out; a fixed
   fraction of background (no-damage) images is kept as hard negatives.
4. Split train/val/test by *groups of consecutive frames* (RDD images are
   numbered in capture order, and neighbouring frames can show the same
   stretch of road). Grouping reduces leakage between splits.
5. Write ``images/<split>``, ``labels/<split>``, ``data.yaml``,
   ``manifest.csv`` and ``stats.json`` to ``paths.processed_data``.

Usage:
    python ml/prepare_dataset.py [--max-images 3000] [--overwrite]
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import shutil
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from roaddamage.config import load_config, resolve_path  # noqa: E402

log = logging.getLogger("prepare")
GROUP_SIZE = 25  # consecutive frames that are kept in the same split


@dataclass
class Box:
    cls: str
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass
class Sample:
    country: str
    image: Path
    width: int
    height: int
    boxes: list[Box] = field(default_factory=list)
    dropped_labels: Counter = field(default_factory=Counter)

    @property
    def classes(self) -> set[str]:
        return {b.cls for b in self.boxes}


def parse_xml(xml_path: Path, images_dir: Path, country: str, class_map: dict, min_px: int) -> Sample | None:
    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError as exc:
        log.warning("Unreadable XML %s: %s", xml_path.name, exc)
        return None
    fname = root.findtext("filename") or (xml_path.stem + ".jpg")
    image = images_dir / fname
    if not image.exists():
        image = images_dir / (xml_path.stem + ".jpg")
    if not image.exists():
        log.warning("Missing image for %s", xml_path.name)
        return None
    size = root.find("size")
    w = int(float(size.findtext("width", "0"))) if size is not None else 0
    h = int(float(size.findtext("height", "0"))) if size is not None else 0
    if w <= 0 or h <= 0:
        import cv2

        img = cv2.imread(str(image))
        if img is None:
            log.warning("Unreadable image %s", image)
            return None
        h, w = img.shape[:2]

    sample = Sample(country, image, w, h)
    for obj in root.findall("object"):
        code = (obj.findtext("name") or "").strip()
        if code not in class_map:
            sample.dropped_labels[code or "<empty>"] += 1
            continue
        bb = obj.find("bndbox")
        if bb is None:
            sample.dropped_labels["no_bndbox"] += 1
            continue
        x1, y1, x2, y2 = (float(bb.findtext(k, "nan")) for k in ("xmin", "ymin", "xmax", "ymax"))
        # clip to image and validate
        x1, x2 = sorted((max(0.0, min(x1, w)), max(0.0, min(x2, w))))
        y1, y2 = sorted((max(0.0, min(y1, h)), max(0.0, min(y2, h))))
        if (x2 - x1) < min_px or (y2 - y1) < min_px:
            sample.dropped_labels["too_small"] += 1
            continue
        sample.boxes.append(Box(class_map[code], x1, y1, x2, y2))
    return sample


def collect(raw_root: Path, countries: list[str], class_map: dict, min_px: int) -> list[Sample]:
    samples = []
    for country in countries:
        base = raw_root / "RDD2022" / country / "train"
        xml_dir, img_dir = base / "annotations" / "xmls", base / "images"
        if not xml_dir.exists():
            raise SystemExit(f"{xml_dir} not found. Run: python ml/download_dataset.py")
        xmls = sorted(xml_dir.glob("*.xml"))
        log.info("%s: %d annotation files", country, len(xmls))
        for x in xmls:
            s = parse_xml(x, img_dir, country, class_map, min_px)
            if s is not None:
                samples.append(s)
    return samples


def select_subset(samples: list[Sample], max_images: int | None, bg_frac: float, rng: random.Random) -> list[Sample]:
    pos = [s for s in samples if s.boxes]
    neg = [s for s in samples if not s.boxes]
    if max_images is None or max_images >= len(samples):
        return samples
    n_neg = min(len(neg), int(round(max_images * bg_frac)))
    n_pos = min(len(pos), max_images - n_neg)

    # inverse-frequency weighting by the rarest class present in the image
    img_freq = Counter(c for s in pos for c in s.classes)
    weights = [max(1.0 / img_freq[c] for c in s.classes) for s in pos]
    # Efraimidis-Spirakis weighted sampling without replacement
    keys = [rng.random() ** (1.0 / w) for w in weights]
    order = sorted(range(len(pos)), key=lambda i: keys[i], reverse=True)
    chosen = [pos[i] for i in order[:n_pos]] + rng.sample(neg, n_neg)
    return chosen


def split_groups(samples: list[Sample], ratios: dict, rng: random.Random) -> dict[str, list[Sample]]:
    groups: dict[tuple, list[Sample]] = defaultdict(list)
    for s in samples:
        digits = "".join(ch for ch in s.image.stem if ch.isdigit())
        idx = int(digits) if digits else hash(s.image.stem)
        groups[(s.country, idx // GROUP_SIZE)].append(s)
    keys = sorted(groups)
    rng.shuffle(keys)
    total = len(samples)
    out = {"train": [], "val": [], "test": []}
    targets = {"val": ratios["val"] * total, "test": ratios["test"] * total}
    for k in keys:
        if len(out["test"]) < targets["test"]:
            out["test"].extend(groups[k])
        elif len(out["val"]) < targets["val"]:
            out["val"].extend(groups[k])
        else:
            out["train"].extend(groups[k])
    return out


def to_yolo(s: Sample, classes: list[str]) -> str:
    lines = []
    for b in s.boxes:
        cx = (b.x1 + b.x2) / 2 / s.width
        cy = (b.y1 + b.y2) / 2 / s.height
        bw = (b.x2 - b.x1) / s.width
        bh = (b.y2 - b.y1) / s.height
        lines.append(f"{classes.index(b.cls)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return "\n".join(lines) + ("\n" if lines else "")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config()
    dcfg = cfg["dataset"]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-images", type=int, default=dcfg["max_images"])
    ap.add_argument("--countries", nargs="+", default=dcfg["countries"])
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    classes: list[str] = dcfg["classes"]
    class_map: dict = dcfg["class_map"]
    unknown = set(class_map.values()) - set(classes)
    if unknown:
        raise SystemExit(f"class_map targets not in classes: {unknown}")

    out_root = resolve_path(cfg["paths"]["processed_data"])
    if (out_root / "train.txt").exists() or out_root.name != "rdd_subset":
        raise SystemExit(f"{out_root} is not the baseline subset. Build it with the frozen baseline config:\n"
                         "  ROADDAMAGE_CONFIG_DIR=ml/experiments/baseline512 python ml/prepare_dataset.py\n"
                         "then the deployed dataset with: python ml/prepare_experiment_dataset.py")
    if out_root.exists():
        if not args.overwrite:
            raise SystemExit(f"{out_root} exists. Use --overwrite to rebuild.")
        shutil.rmtree(out_root)

    rng = random.Random(dcfg["seed"])
    samples = collect(resolve_path(cfg["paths"]["raw_data"]), args.countries, class_map, dcfg["min_box_size_px"])
    dropped = sum((s.dropped_labels for s in samples), Counter())
    log.info("Parsed %d images (%d with target damage). Dropped labels: %s",
             len(samples), sum(bool(s.boxes) for s in samples), dict(dropped))

    subset = select_subset(samples, args.max_images, dcfg["background_fraction"], rng)
    splits = split_groups(subset, dcfg["split"], rng)

    stats: dict = {"classes": classes, "countries": args.countries, "group_size": GROUP_SIZE,
                   "source_images": len(samples), "dropped_labels": dict(dropped), "splits": {}}
    manifest = ["split,country,image,width,height,n_boxes,classes"]
    for split, items in splits.items():
        img_dir, lbl_dir = out_root / "images" / split, out_root / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        cls_count, img_count = Counter(), Counter()
        for s in items:
            shutil.copy2(s.image, img_dir / s.image.name)
            (lbl_dir / f"{s.image.stem}.txt").write_text(to_yolo(s, classes))
            cls_count.update(b.cls for b in s.boxes)
            img_count.update(s.classes)
            manifest.append(f"{split},{s.country},{s.image.name},{s.width},{s.height},{len(s.boxes)},"
                            f"{'|'.join(sorted(s.classes))}")
        stats["splits"][split] = {
            "images": len(items),
            "background_images": sum(not s.boxes for s in items),
            "instances": {c: cls_count.get(c, 0) for c in classes},
            "images_with_class": {c: img_count.get(c, 0) for c in classes},
            "countries": dict(Counter(s.country for s in items)),
        }
        log.info("%-5s %4d images | %s", split, len(items), stats["splits"][split]["instances"])

    data_yaml = {"path": str(out_root), "train": "images/train", "val": "images/val", "test": "images/test",
                 "names": {i: c for i, c in enumerate(classes)}}
    import yaml

    (out_root / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False))
    (out_root / "manifest.csv").write_text("\n".join(manifest) + "\n")
    (out_root / "stats.json").write_text(json.dumps(stats, indent=2))
    log.info("Wrote %s. Next: python ml/verify_dataset.py", out_root / "data.yaml")


if __name__ == "__main__":
    main()
