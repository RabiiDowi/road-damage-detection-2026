"""Compare evaluated model configurations (accuracy vs speed vs size).

Reads outputs/evaluation/<run>/metrics.json for each run (produced by
evaluate.py) and writes:
  outputs/evaluation/model_comparison.csv / .md
  outputs/evaluation/model_comparison.png   (metric bars + accuracy/latency trade-off)

Usage:
    python ml/compare_models.py --runs yolo11n_rdd yolo11s_rdd
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from roaddamage.config import load_config, resolve_path  # noqa: E402


def to_markdown(df: pd.DataFrame) -> str:
    """Markdown table without the optional `tabulate` dependency (models as columns)."""
    t = df.set_index("model").T
    lines = ["| metric | " + " | ".join(t.columns) + " |", "|---" * (len(t.columns) + 1) + "|"]
    for name, row in t.iterrows():
        lines.append(f"| {name} | " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=[f"{m}_rdd" for m in cfg["model"]["candidates"]])
    args = ap.parse_args()
    ev = resolve_path(cfg["paths"]["evaluation_dir"])

    rows = []
    for run in args.runs:
        f = ev / run / "metrics.json"
        if not f.exists():
            print(f"skip {run}: {f} missing (run evaluate.py first)")
            continue
        m = json.loads(f.read_text())
        dev = m["latency"]["device"]
        train = ev / f"training_{run}.json"
        tinfo = json.loads(train.read_text()) if train.exists() else {}
        op = next((r for r in m.get("operating_point", {}).get("rows", []) if r["class"] == "all"), {})
        per_class = {f"mAP50_{c['class']}": c["mAP50"] for c in m.get("per_class", [])}
        rows.append({"model": run, **m["overall"],
                     "P@conf": op.get("precision"), "R@conf": op.get("recall"), "F1@conf": op.get("f1"),
                     **per_class,
                     f"latency_{dev}_ms": m["latency"][dev]["mean_ms"], "latency_cpu_ms": m["latency"]["cpu"]["mean_ms"],
                     "fps_cpu": m["latency"]["cpu"]["fps"], "size_mb": m["model"]["size_mb"],
                     "params_m": m["model"]["parameters_m"], "train_time_min": tinfo.get("train_time_min"),
                     "epochs": tinfo.get("epochs_requested")})
    if not rows:
        raise SystemExit("No metrics found.")
    df = pd.DataFrame(rows)
    df.to_csv(ev / "model_comparison.csv", index=False)
    (ev / "model_comparison.md").write_text(to_markdown(df))
    print(df.to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    mets = ["precision", "recall", "mAP50", "mAP50_95"]
    width = 0.8 / len(df)
    for i, (_, r) in enumerate(df.iterrows()):
        axes[0].bar([j + i * width for j in range(len(mets))], [r[m] for m in mets], width, label=r["model"])
    axes[0].set_xticks([j + width * (len(df) - 1) / 2 for j in range(len(mets))], mets)
    axes[0].set_ylim(0, 1); axes[0].set_title("Detection metrics (test split)"); axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)
    for _, r in df.iterrows():
        axes[1].scatter(r["latency_cpu_ms"], r["mAP50"], s=40 + 25 * r["size_mb"], alpha=0.7)
        axes[1].annotate(f"{r['model']}\n{r['size_mb']} MB", (r["latency_cpu_ms"], r["mAP50"]),
                         textcoords="offset points", xytext=(10, -4))
    axes[1].set_xlim(0, df["latency_cpu_ms"].max() * 1.35); axes[1].set_ylim(0, max(0.5, df["mAP50"].max() * 1.3))
    axes[1].set_xlabel("CPU latency per image (ms, lower is better)"); axes[1].set_ylabel("mAP@50")
    axes[1].set_title("Accuracy vs speed trade-off (marker size ~ model size)"); axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ev / "model_comparison.png", dpi=150)
    print(f"\nWrote {ev / 'model_comparison.csv'}, .md and .png")


if __name__ == "__main__":
    main()
