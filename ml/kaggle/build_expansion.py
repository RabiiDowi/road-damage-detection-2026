"""Build the US + China-MotorBike expansion (new files only; the existing pack, lists and test sets are untouched).

* United_States: grouped split exactly like Japan - 25-frame groups (prepare_dataset.GROUP_SIZE), 70/15/15,
  seed 42; inside each split all positives are kept and backgrounds are capped at 10 %.
* China_MotorBike: reserved ENTIRELY as an unseen-country test set (`test_unseen_cm`); never used for
  training, validation, model selection, thresholds or calibration.
* New lists: train_us, val_us, test_us, test_unseen_cm,
             b2_train_unique (= japan_train_unique + train_us), b2_train_rfs (RFS t=0.5 recomputed),
             val_b2 (= val_ci_japan + val_us).
* Output: data/processed/kaggle_expansion/
    images/ + labels/                 local pool for the new images (used by local evaluation)
    upload/                           what goes to Kaggle (private dataset <user>/rdd-expansion):
        expansion_images.zip          all new images (stored, not recompressed)
        expansion_labels.json         {stem: YOLO label text}
        EXPANSION_SHA256SUMS          sha256 of every image and label file
        lists/*.txt, stats.json, dataset-metadata.json
Usage: python ml/kaggle/build_expansion.py --dataset-id <user>/rdd-expansion [--overwrite]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
import zipfile
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "ml")); sys.path.insert(0, str(REPO / "ml/kaggle"))
from build_pack import classes_of, rfs  # noqa: E402
from prepare_dataset import GROUP_SIZE, collect, split_groups, to_yolo  # noqa: E402
from prepare_experiment_dataset import group_key  # noqa: E402
from roaddamage.config import load_config  # noqa: E402

PACK = REPO / "data/processed/kaggle_pack"
OUT = REPO / "data/processed/kaggle_expansion"


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def keep_with_bg_cap(items, bg_frac, rng):
    pos = [s for s in items if s.boxes]; neg = [s for s in items if not s.boxes]
    n_bg = min(len(neg), round(len(pos) * bg_frac / (1 - bg_frac)))
    return pos + rng.sample(neg, n_bg), {"positive": len(pos), "background_kept": n_bg, "background_dropped": len(neg) - n_bg}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset-id", required=True); ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    cfg = load_config(); d = cfg["dataset"]; classes = d["classes"]
    if OUT.exists():
        if not a.overwrite:
            raise SystemExit(f"{OUT} exists; use --overwrite")
        shutil.rmtree(OUT)
    for sub in ("images", "labels", "upload/lists"):
        (OUT / sub).mkdir(parents=True)
    rng = random.Random(d["seed"])
    raw = REPO / cfg["paths"]["raw_data"]
    stats, lists, labels = {"group_size": GROUP_SIZE, "seed": d["seed"]}, {}, {}

    us = collect(raw, ["United_States"], d["class_map"], d["min_box_size_px"])
    sp = split_groups(us, d["split"], rng)
    for split, items in sp.items():
        keep, st = keep_with_bg_cap(items, d["background_fraction"], rng)
        lists[f"{split}_us"] = sorted(s.image.name for s in keep)
        st["groups"] = len({group_key("United_States", s.image.stem) for s in items})
        st["instances"] = {c: sum(b.cls == c for s in keep for b in s.boxes) for c in classes}
        stats[f"us_{split}"] = st
        for s in keep:
            labels[s.image.stem] = to_yolo(s, classes); shutil.copy2(s.image, OUT / "images" / s.image.name)
    gs = {k: {group_key("United_States", Path(n).stem) for n in lists[f"{k}_us"]} for k in ("train", "val", "test")}
    assert not (gs["train"] & gs["val"] or gs["train"] & gs["test"] or gs["val"] & gs["test"]), "US group leakage"

    cm = collect(raw, ["China_MotorBike"], d["class_map"], d["min_box_size_px"])
    keep, st = keep_with_bg_cap(cm, d["background_fraction"], rng)
    lists["test_unseen_cm"] = sorted(s.image.name for s in keep)
    st["instances"] = {c: sum(b.cls == c for s in keep for b in s.boxes) for c in classes}
    stats["china_motorbike_unseen_test"] = st
    for s in keep:
        labels[s.image.stem] = to_yolo(s, classes); shutil.copy2(s.image, OUT / "images" / s.image.name)

    # name collisions with the existing pool would silently overwrite images on Kaggle
    existing = {p.name for p in (PACK / "pool/images").glob("*.jpg")}
    assert not existing & {p.name for p in (OUT / "images").glob("*.jpg")}, "file-name collision with the existing pool"

    for stem, txt in labels.items():
        (OUT / "labels" / f"{stem}.txt").write_text(txt)
    base = lambda n: [ln.strip() for ln in (PACK / "lists" / f"{n}.txt").read_text().splitlines() if ln.strip()]  # noqa: E731
    lists["b2_train_unique"] = base("japan_train_unique") + lists["train_us"]
    lists["val_b2"] = base("val_ci_japan") + lists["val_us"]
    lab_of = lambda n: (OUT / "labels" / f"{Path(n).stem}.txt") if (OUT / "labels" / f"{Path(n).stem}.txt").exists() \
        else (PACK / "pool/labels" / f"{Path(n).stem}.txt")  # noqa: E731
    nc = [(n, classes_of(lab_of(n), classes)) for n in lists["b2_train_unique"]]
    lists["b2_train_rfs"], stats["b2_train_rfs_class_factor"] = rfs(nc, classes, 0.5, random.Random(d["seed"]))
    for k, v in lists.items():
        (OUT / "upload/lists" / f"{k}.txt").write_text("\n".join(v) + "\n")

    def inst(names):
        c = Counter()
        for n in names:
            for ln in lab_of(n).read_text().splitlines():
                if ln.strip():
                    c[classes[int(ln.split()[0])]] += 1
        return {k: c[k] for k in classes}
    stats["lists"] = {k: {"lines": len(v), "unique_images": len(set(v)), "instances_per_epoch": inst(v)} for k, v in lists.items()}

    # ---- upload payload ----
    up = OUT / "upload"
    with zipfile.ZipFile(up / "expansion_images.zip", "w", zipfile.ZIP_STORED) as z:
        for p in sorted((OUT / "images").glob("*.jpg")):
            z.write(p, p.name)
    (up / "expansion_labels.json").write_text(json.dumps(labels, sort_keys=True))
    with open(up / "EXPANSION_SHA256SUMS", "w") as fh:
        for p in sorted((OUT / "images").glob("*.jpg")):
            fh.write(f"{sha(p.read_bytes())}  images/{p.name}\n")
        for stem in sorted(labels):
            fh.write(f"{sha(labels[stem].encode())}  labels/{stem}.txt\n")
    (up / "stats.json").write_text(json.dumps(stats, indent=1))
    (up / "dataset-metadata.json").write_text(json.dumps({"title": "rdd-expansion", "id": a.dataset_id,
                                                          "licenses": [{"name": "CC-BY-4.0"}]}, indent=1))
    print(json.dumps({k: v for k, v in stats.items() if k != "lists"}, indent=1))
    print({k: (v["lines"], v["unique_images"]) for k, v in stats["lists"].items()})
    print("upload MB:", round(sum(p.stat().st_size for p in up.rglob("*") if p.is_file()) / 1e6, 1))


if __name__ == "__main__":
    main()
