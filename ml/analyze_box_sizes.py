"""Distribution of the severity metrics over the ground-truth training boxes.

Used to justify / calibrate the thresholds in configs/severity.yaml: prints
per-class percentiles of the metric each class uses, the share of boxes that
fall into Low / Medium / High with the current thresholds, and saves
histograms to outputs/evaluation/severity_metric_distribution.png.

Usage:
    python ml/analyze_box_sizes.py [--split train]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from roaddamage.config import load_config, resolve_path  # noqa: E402
from roaddamage.severity import SeverityEstimator  # noqa: E402


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    args = ap.parse_args()

    root = resolve_path(cfg["paths"]["processed_data"])
    names = yaml.safe_load((root / "data.yaml").read_text())["names"]
    sev = SeverityEstimator.from_config()
    values: dict[str, list[float]] = defaultdict(list)
    # metrics are scale-invariant, so normalised YOLO coordinates can be used directly (W = H = 1)
    for lp in (root / "labels" / args.split).glob("*.txt"):
        for line in lp.read_text().splitlines():
            c, cx, cy, w, h = line.split()
            cls = names[int(c)]
            rule = sev.class_rules.get(cls, sev.default_rule)
            cx, cy, w, h = map(float, (cx, cy, w, h))
            values[cls].append(sev.compute_metric(rule["metric"], [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1, 1))

    report = {}
    fig, axes = plt.subplots(1, len(values), figsize=(4 * len(values), 3.4))
    for ax, (cls, v) in zip(np.atleast_1d(axes), sorted(values.items())):
        v = np.array(v)
        rule = sev.class_rules.get(cls, sev.default_rule)
        t = rule["thresholds"]
        levels = [sev.level_from(x, t) for x in v]
        share = {lv: round(levels.count(lv) / len(v), 3) for lv in ("Low", "Medium", "High")}
        pct = {f"p{p}": round(float(np.percentile(v, p)), 4) for p in (10, 25, 33, 50, 66, 75, 90)}
        report[cls] = {"metric": rule["metric"], "n": len(v), "thresholds": t, "percentiles": pct, "level_share": share}
        ax.hist(v, bins=40, color="#4c78a8", alpha=0.85)
        for x in t:
            ax.axvline(x, color="#e45756", ls="--")
        ax.set_title(f"{cls} ({rule['metric']})", fontsize=10)
        ax.set_xlabel("metric value"); ax.set_ylabel("boxes")
    fig.suptitle("Severity metric distribution on ground-truth boxes (dashed = thresholds)")
    fig.tight_layout()
    out = resolve_path(cfg["paths"]["evaluation_dir"])
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "severity_metric_distribution.png", dpi=140)
    (out / "severity_metric_distribution.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
