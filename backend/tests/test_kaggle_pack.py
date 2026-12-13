"""Integrity tests for the Kaggle package (skipped if it has not been built)."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
PACK = REPO / "data/processed/kaggle_pack"
sys.path.insert(0, str(REPO / "ml"))
sys.path.insert(0, str(REPO / "ml/kaggle"))
needs_pack = pytest.mark.skipif(not (PACK / "stats.json").exists(), reason="kaggle pack not built")


def _lst(name):
    return [ln.strip() for ln in (PACK / "lists" / f"{name}.txt").read_text().splitlines() if ln.strip()]


def _group(name):
    stem = Path(name).stem
    country = stem.split("_")[0]
    digits = "".join(c for c in stem if c.isdigit())
    return country, int(digits) // 25


def test_eval_matching_is_identical_to_project_evaluator():
    import evaluate
    import eval_lists
    rng = np.random.default_rng(0)
    for _ in range(200):
        n, m = rng.integers(0, 8, 2)
        pb = rng.uniform(0, 100, (n, 2)); pb = np.hstack([pb, pb + rng.uniform(5, 40, (n, 2))])
        gb = rng.uniform(0, 100, (m, 2)); gb = np.hstack([gb, gb + rng.uniform(5, 40, (m, 2))])
        pc, gc, pf = rng.integers(0, 4, n), rng.integers(0, 4, m), rng.uniform(0, 1, n)
        a, b = evaluate.match(pb, pc, pf, gb, gc), eval_lists.match(pb, pc, pf, gb, gc)
        assert (a[0] == b[0]).all() and (a[1] == b[1]).all()


def test_every_experiment_refers_to_existing_lists():
    from experiments import EXPERIMENTS, TEST_LISTS
    if not (PACK / "lists").exists():
        pytest.skip("pack not built")
    names = {p.stem for p in (PACK / "lists").glob("*.txt")}
    names |= {p.stem for p in (REPO / "data/processed/kaggle_expansion/upload/lists").glob("*.txt")}
    for e in EXPERIMENTS.values():
        assert e["train"] in names and e["val"] in names
    assert set(TEST_LISTS) <= names


@needs_pack
def test_czech_india_val_test_identical_to_original():
    for split, key in (("val", "val_ci"), ("test", "test_ci")):
        orig = sorted(p.name for p in (REPO / "data/processed/rdd_subset/images" / split).glob("*.jpg"))
        assert _lst(key) == orig


@needs_pack
def test_no_frame_group_shared_between_training_and_evaluation():
    evals = {g for k in ("val_ci", "test_ci", "val_japan", "test_japan") for g in map(_group, _lst(k))}
    for tr in ("baseline_train", "full_train_unique", "japan_train_unique", "japan_train_rfs", "full_train_rfs"):
        assert not ({_group(n) for n in _lst(tr)} & evals), tr
    assert not ({_group(n) for n in _lst("val_japan")} & {_group(n) for n in _lst("test_japan")})


@needs_pack
def test_rfs_lists_only_repeat_their_unique_counterparts():
    assert set(_lst("full_train_rfs")) == set(_lst("full_train_unique"))
    assert set(_lst("japan_train_rfs")) == set(_lst("japan_train_unique"))
    for k in ("val_ci", "test_ci", "val_japan", "test_japan", "full_train_unique", "japan_train_unique"):
        assert len(_lst(k)) == len(set(_lst(k))), k


@needs_pack
def test_every_listed_image_has_image_and_label():
    pool = {p.name for p in (PACK / "pool/images").glob("*.jpg")}
    labels = {p.stem for p in (PACK / "pool/labels").glob("*.txt")}
    for f in (PACK / "lists").glob("*.txt"):
        for n in set(_lst(f.stem)):
            assert n in pool and Path(n).stem in labels, (f.stem, n)


@needs_pack
def test_checksums():
    import hashlib
    for ln in (PACK / "SHA256SUMS").read_text().splitlines():
        h, rel = ln.split()
        assert hashlib.sha256((PACK / rel).read_bytes()).hexdigest() == h, rel


def test_notebook_is_valid_json_with_reference_values():
    import json
    nb = json.loads((REPO / "ml/kaggle/rdd_kaggle.ipynb").read_text())
    src = "".join("".join(c["source"]) for c in nb["cells"])
    assert "REF_PLACEHOLDER" not in src
    assert importlib.util.find_spec("yaml")


XP = REPO / "data/processed/kaggle_expansion"
needs_xp = pytest.mark.skipif(not (XP / "upload/stats.json").exists(), reason="expansion not built")


def _xl(name):
    p = XP / "upload/lists" / f"{name}.txt"
    return [ln.strip() for ln in p.read_text().splitlines() if ln.strip()]


@needs_xp
def test_expansion_us_splits_have_no_group_leakage():
    g = {k: {_group(n) for n in _xl(f"{k}_us")} for k in ("train", "val", "test")}
    assert not (g["train"] & g["val"]) and not (g["train"] & g["test"]) and not (g["val"] & g["test"])


@needs_xp
def test_unseen_country_is_never_trained_or_validated_on():
    unseen = set(_xl("test_unseen_cm"))
    assert unseen and all(n.startswith("China_MotorBike") for n in unseen)
    for name in ("b2_train_unique", "b2_train_rfs", "val_b2", "train_us", "val_us"):
        assert not unseen & set(_xl(name)), name
    for p in (PACK / "lists").glob("*.txt"):
        assert not unseen & set(_lst(p.stem)), p.stem


@needs_xp
def test_expansion_keeps_fixed_test_sets_out_of_training():
    train = set(_xl("b2_train_unique")) | set(_xl("val_b2"))
    for t in ("test_ci", "test_japan"):
        assert not train & set(_lst(t)), t
    assert not train & set(_xl("test_us"))
    assert set(_xl("b2_train_rfs")) == set(_xl("b2_train_unique"))
    assert set(_xl("b2_train_unique")) == set(_lst("japan_train_unique")) | set(_xl("train_us"))


@needs_xp
def test_expansion_files_and_checksums():
    import hashlib
    rows = [ln.split() for ln in (XP / "upload/EXPANSION_SHA256SUMS").read_text().splitlines() if ln.strip()]
    for h, rel in rows[::97]:
        assert hashlib.sha256((XP / rel).read_bytes()).hexdigest() == h, rel
    names = set().union(*(_xl(k) for k in ("train_us", "val_us", "test_us", "test_unseen_cm")))
    assert all((XP / "images" / n).exists() and (XP / "labels" / f"{Path(n).stem}.txt").exists() for n in names)


@needs_xp
def test_expansion_lists_ship_flat_in_labels_dataset():
    """Kaggle drops sub-folders on upload: every expansion list must also exist as a flat, checksummed file."""
    import hashlib
    lab = REPO / "data/processed/kaggle_labels"
    rows = dict(reversed(ln.split()) for ln in (lab / "LISTS_SHA256SUMS").read_text().splitlines() if ln.strip())
    for p in (XP / "upload/lists").glob("*.txt"):
        assert p.name in rows, p.name
        assert hashlib.sha256((lab / p.name).read_bytes()).hexdigest() == rows[p.name] == hashlib.sha256(p.read_bytes()).hexdigest()
