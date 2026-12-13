"""Audit check: where do the severity thresholds come from, and do they still fit the deployed model's data?

Recomputes p50 / p85 of each class's severity metric on ground-truth boxes for
  baseline_train   data/processed/rdd_subset train   (what the thresholds were calibrated on)
  full640_unique   data/processed/rdd_full640 train, each image once
  full640_rfs      the same, weighted as the model saw it (train.txt with repeat-factor duplicates)
  test             the shared test split
and the Low/Medium/High shares the CURRENT thresholds give on each. Linear cracks are also pooled,
as in the original calibration. Does not change any config.
Usage: python ml/experiments/audit/severity_provenance.py
"""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np, yaml
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "ml"))
from roaddamage.severity import SeverityEstimator  # noqa: E402

sev = SeverityEstimator(yaml.safe_load((REPO / "ml/configs/severity.yaml").read_text()))
names = yaml.safe_load((REPO / "data/processed/rdd_full640/data.yaml").read_text())["names"]


def values(label_files):
    v = defaultdict(list)
    for lp, w in label_files:
        for line in lp.read_text().splitlines():
            c, cx, cy, bw, bh = line.split(); cls = names[int(c)]
            cx, cy, bw, bh = map(float, (cx, cy, bw, bh))
            m = sev.compute_metric(sev.class_rules[cls]["metric"], [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1, 1)
            v[cls] += [m] * w
    v["linear_pooled"] = v["longitudinal_crack"] + v["transverse_crack"]
    return v


full = REPO / "data/processed/rdd_full640"
rep = Counter(Path(l.strip()).stem for l in (full / "train.txt").read_text().splitlines() if l.strip())
sets = {"baseline_train": [(p, 1) for p in (REPO / "data/processed/rdd_subset/labels/train").glob("*.txt")],
        "full640_unique": [(p, 1) for p in (full / "labels/train").glob("*.txt")],
        "full640_rfs": [(p, rep.get(p.stem, 0)) for p in (full / "labels/train").glob("*.txt")],
        "test": [(p, 1) for p in (full / "labels/test").glob("*.txt")]}
out = {"thresholds_in_config": {c: r["thresholds"] for c, r in sev.class_rules.items()}, "sets": {}}
for s, files in sets.items():
    v = values(files); out["sets"][s] = {}
    for cls, x in sorted(v.items()):
        x = np.array(x); t = sev.class_rules.get(cls, sev.class_rules["longitudinal_crack"])["thresholds"]
        lv = Counter(sev.level_from(a, t) for a in x)
        out["sets"][s][cls] = {"n_boxes": len(x), "p50": round(float(np.percentile(x, 50)), 4), "p85": round(float(np.percentile(x, 85)), 4),
                               "share_low_med_high_current_thresholds": [round(lv[k] / len(x), 3) for k in ("Low", "Medium", "High")]}
p = REPO / "outputs/evaluation/audit"; p.mkdir(parents=True, exist_ok=True)
(p / "severity_provenance.json").write_text(json.dumps(out, indent=1))
for cls in ("pothole", "alligator_crack", "linear_pooled", "longitudinal_crack", "transverse_crack"):
    print(f"{cls:20s}", "  ".join(f"{s}: p50 {out['sets'][s][cls]['p50']:.3f} p85 {out['sets'][s][cls]['p85']:.3f} L/M/H {out['sets'][s][cls]['share_low_med_high_current_thresholds']}" for s in sets))
