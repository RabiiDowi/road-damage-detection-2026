"""Build the small private Kaggle dataset that removes the 10-minute label copy.

All 12,980 YOLO label files go into ONE plain JSON file (Kaggle never unpacks it), plus a SHA-256
of every pool file (images + labels). On Kaggle the notebook writes the labels from labels.json to
local disk and then verifies every image and every label against POOL_SHA256SUMS.
Output: data/processed/kaggle_labels/ (labels.json, POOL_SHA256SUMS, LABELS_SOURCE.json, dataset-metadata.json)
Usage: python ml/kaggle/build_labels_ds.py --dataset-id <user>/rdd-labels
"""
import argparse
import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PACK = REPO / "data/processed/kaggle_pack"
OUT = REPO / "data/processed/kaggle_labels"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset-id", required=True); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    labels = {p.stem: p.read_text() for p in sorted((PACK / "pool/labels").glob("*.txt"))}
    images = sorted(p.stem for p in (PACK / "pool/images").glob("*.jpg"))
    assert sorted(labels) == images, "every image needs exactly one label file"
    (OUT / "labels.json").write_text(json.dumps(labels, sort_keys=True))
    sums = (PACK / "POOL_SHA256SUMS").read_text()
    for ln in sums.splitlines():                       # the label text must reproduce the original file bytes
        h, rel = ln.split()
        if rel.startswith("labels/"):
            assert hashlib.sha256(labels[Path(rel).stem].encode()).hexdigest() == h, rel
    (OUT / "POOL_SHA256SUMS").write_text(sums)
    (OUT / "LABELS_SOURCE.json").write_text(json.dumps({
        "pack_SHA256SUMS_sha256": hashlib.sha256((PACK / "SHA256SUMS").read_bytes()).hexdigest(),
        "labels_json_sha256": hashlib.sha256((OUT / "labels.json").read_bytes()).hexdigest(),
        "n_labels": len(labels), "n_pool_files_hashed": len(sums.splitlines())}, indent=1))
    (OUT / "dataset-metadata.json").write_text(json.dumps(
        {"title": "rdd-labels", "id": a.dataset_id, "licenses": [{"name": "CC-BY-4.0"}]}, indent=1))
    print(json.loads((OUT / "LABELS_SOURCE.json").read_text()), round((OUT / "labels.json").stat().st_size / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
