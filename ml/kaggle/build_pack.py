"""Build the Kaggle dataset package: one image pool + plain-text split lists (+ code and weights).

Nothing existing is modified. Output: data/processed/kaggle_pack/ (refuses to overwrite unless --overwrite).

Layout
  pool/images/<name>.jpg, pool/labels/<stem>.txt     every image used by any experiment (Czech, India, Japan)
  lists/<split>.txt                                   one image file name per line (repeats = oversampling)
      baseline_train        rdd_subset train (2,098)                      - baseline recipe
      full_train_unique     rdd_full640 train, each image once (3,301)    - full640 without RFS
      full_train_rfs        rdd_full640 train.txt (with RFS repeats)       - deployed full640 recipe
      japan_train_unique    full_train_unique + Japan train
      japan_train_rfs       the same with repeat-factor sampling recomputed on the combined set
      val_ci / test_ci      the fixed Czech+India val/test (byte-identical to rdd_subset)
      val_japan / test_japan Japan hold-outs (25-frame-group split, never used for training)
      val_ci_japan          val_ci + val_japan (model selection for the +Japan runs)
  code/                    ml/kaggle/*.py and ml/evaluate.py helpers needed on Kaggle
  weights/                 COCO-pretrained yolo11n/yolo11s + our baseline and deployed models (for the parity check)
  stats.json, manifest.csv, SHA256SUMS

Japan split (leakage-safe): the same rule as the original dataset - images are grouped into blocks of
25 consecutive frame numbers (prepare_dataset.GROUP_SIZE) and whole groups go to train/val/test
(70/15/15 by image count, seed 42). Within each split all positive images are kept and background
images are capped at 10%, mirroring how the Czech/India subset was built.

Usage: python ml/kaggle/build_pack.py [--overwrite]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "ml"))
from prepare_dataset import GROUP_SIZE, collect, split_groups, to_yolo  # noqa: E402
from prepare_experiment_dataset import group_key  # noqa: E402
from roaddamage.config import load_config  # noqa: E402

SUBSET = REPO / "data/processed/rdd_subset"
FULL = REPO / "data/processed/rdd_full640"
OUT = REPO / "data/processed/kaggle_pack"
CODE = ["ml/kaggle/kaggle_train.py", "ml/kaggle/kaggle_bench.py", "ml/kaggle/eval_lists.py", "ml/kaggle/experiments.py",
        "ml/kaggle/rdd_kaggle.ipynb", "ml/kaggle/KAGGLE_SETUP.md"]
WEIGHTS = ["models/yolo11n.pt", "models/yolo11s.pt", "models/yolo11n_rdd.pt", "models/yolo11n_rdd_full640.pt"]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rfs(names_classes: list[tuple[str, set]], classes: list[str], t: float, rng: random.Random):
    n = len(names_classes)
    freq = Counter(c for _, cs in names_classes for c in cs)
    r_cls = {c: max(1.0, math.sqrt(t / (freq[c] / n))) if freq[c] else 1.0 for c in classes}
    lines = []
    for name, cs in names_classes:
        r = max([r_cls[c] for c in cs], default=1.0)
        k = int(math.floor(r)) + (1 if rng.random() < r - math.floor(r) else 0)
        lines += [name] * k
    rng.shuffle(lines)
    return lines, {c: round(v, 3) for c, v in r_cls.items()}


def classes_of(label: Path, classes: list[str]) -> set:
    return {classes[int(ln.split()[0])] for ln in label.read_text().splitlines() if ln.strip()}


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--overwrite", action="store_true"); ap.add_argument("--zip", action="store_true"); args = ap.parse_args()
    cfg = load_config(); d = cfg["dataset"]; classes = d["classes"]
    if OUT.exists():
        if not args.overwrite:
            raise SystemExit(f"{OUT} exists; use --overwrite")
        shutil.rmtree(OUT)
    (OUT / "pool/images").mkdir(parents=True); (OUT / "pool/labels").mkdir(parents=True); (OUT / "lists").mkdir()
    lists: dict[str, list[str]] = {}
    origin: dict[str, str] = {}

    def add(img: Path, lbl_text: str | None, lbl_path: Path | None, tag: str):
        dst = OUT / "pool/images" / img.name
        if dst.exists():
            assert sha(dst) == sha(img), f"different bytes for {img.name}"
        else:
            shutil.copy2(img, dst)
            lp = OUT / "pool/labels" / f"{img.stem}.txt"
            if lbl_path is not None:
                shutil.copy2(lbl_path, lp)
            else:
                lp.write_text(lbl_text)
            origin[img.name] = tag

    # ---- existing Czech + India datasets (exact files) ----
    for split, key in (("train", "baseline_train"), ("val", "val_ci"), ("test", "test_ci")):
        names = sorted(p.name for p in (SUBSET / "images" / split).glob("*.jpg"))
        for n in names:
            add(SUBSET / "images" / split / n, None, SUBSET / "labels" / split / f"{Path(n).stem}.txt", f"rdd_subset/{split}")
        lists[key] = names
    full_names = sorted(p.name for p in (FULL / "images/train").glob("*.jpg"))
    for n in full_names:
        add(FULL / "images/train" / n, None, FULL / "labels/train" / f"{Path(n).stem}.txt", "rdd_full640/train")
    lists["full_train_unique"] = full_names
    lists["full_train_rfs"] = [Path(ln.strip()).name for ln in (FULL / "train.txt").read_text().splitlines() if ln.strip()]

    # ---- Japan: grouped split ----
    rng = random.Random(d["seed"])
    jp = collect(REPO / cfg["paths"]["raw_data"], ["Japan"], d["class_map"], d["min_box_size_px"])
    splits = split_groups(jp, d["split"], rng)
    jstats = {}
    for split, items in splits.items():
        pos = [s for s in items if s.boxes]; neg = [s for s in items if not s.boxes]
        n_bg = min(len(neg), round(len(pos) * d["background_fraction"] / (1 - d["background_fraction"])))
        keep = pos + rng.sample(neg, n_bg)
        for s in keep:
            add(s.image, to_yolo(s, classes), None, f"Japan/{split}")
        lists[f"{split}_japan"] = sorted(s.image.name for s in keep)
        jstats[split] = {"images_in_groups": len(items), "positive": len(pos), "background_kept": n_bg,
                         "background_dropped": len(neg) - n_bg, "groups": len({group_key("Japan", s.image.stem) for s in items}),
                         "instances": {c: sum(b.cls == c for s in keep for b in s.boxes) for c in classes}}
    # leakage assertion: no Japan group in more than one split
    gs = {k: {group_key("Japan", Path(n).stem) for n in lists[f"{k}_japan"]} for k in ("train", "val", "test")}
    assert not (gs["train"] & gs["val"] or gs["train"] & gs["test"] or gs["val"] & gs["test"]), "Japan group leakage"

    lists["japan_train_unique"] = lists["full_train_unique"] + lists["train_japan"]
    nc = [(n, classes_of(OUT / "pool/labels" / f"{Path(n).stem}.txt", classes)) for n in lists["japan_train_unique"]]
    lists["japan_train_rfs"], jr_factor = rfs(nc, classes, 0.5, random.Random(d["seed"]))
    lists["val_ci_japan"] = lists["val_ci"] + lists["val_japan"]
    del lists["train_japan"]
    lists["train_japan_only"] = sorted(n for n in lists["japan_train_unique"] if n.startswith("Japan_"))

    for k, v in lists.items():
        (OUT / "lists" / f"{k}.txt").write_text("\n".join(v) + "\n")

    def inst(names):
        c = Counter()
        for n in names:
            for ln in (OUT / "pool/labels" / f"{Path(n).stem}.txt").read_text().splitlines():
                if ln.strip():
                    c[classes[int(ln.split()[0])]] += 1
        return {k: c[k] for k in classes}
    stats = {"group_size": GROUP_SIZE, "seed": d["seed"], "classes": classes, "japan_split": jstats,
             "japan_train_rfs_class_factor": jr_factor,
             "lists": {k: {"lines": len(v), "unique_images": len(set(v)), "instances_per_epoch": inst(v)} for k, v in lists.items()},
             "pool_images": len(origin)}
    (OUT / "stats.json").write_text(json.dumps(stats, indent=1))
    with open(OUT / "manifest.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["image", "origin"]); w.writerows(sorted(origin.items()))

    (OUT / "code").mkdir(); (OUT / "weights").mkdir()
    for c in CODE:
        shutil.copy2(REPO / c, OUT / "code" / Path(c).name)
    for wgt in WEIGHTS:
        shutil.copy2(REPO / wgt, OUT / "weights" / Path(wgt).name)
    with open(OUT / "POOL_SHA256SUMS", "w") as fh:   # every image + label, verified after the copy on Kaggle
        for p in sorted([*(OUT / "pool/images").glob("*.jpg"), *(OUT / "pool/labels").glob("*.txt")]):
            fh.write(f"{sha(p)}  {p.relative_to(OUT / 'pool')}\n")
    with open(OUT / "SHA256SUMS", "w") as fh:
        for p in sorted([*(OUT / "lists").glob("*.txt"), *(OUT / "weights").glob("*.pt"), *(OUT / "code").glob("*.py")]):
            fh.write(f"{sha(p)}  {p.relative_to(OUT)}\n")
    print(json.dumps({k: v for k, v in stats.items() if k != "lists"}, indent=1))
    print({k: (v["lines"], v["unique_images"]) for k, v in stats["lists"].items()})


if __name__ == "__main__":
    main()


def make_zip() -> Path:
    """Single upload file for Kaggle (stored, JPEGs are already compressed)."""
    import zipfile
    dst = REPO / "data/processed/kaggle_upload/rdd_kaggle_pack.zip"
    dst.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED) as z:
        for p in sorted(OUT.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(OUT))
    return dst


if __name__ == "__main__" and "--zip" in sys.argv:
    print("wrote", make_zip())
