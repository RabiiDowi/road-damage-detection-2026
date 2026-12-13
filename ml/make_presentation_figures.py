"""Collect presentation figures from results that already exist (no new training or inference).

Reads:
  outputs/evaluation/<run>/{metrics,xai_faithfulness,conf_analysis}.json,
  outputs/evaluation/training_<run>.json and existing plots/panels.
Baseline-era copies of the figures are kept in presentation/figures/baseline/.
Writes presentation/figures/ (PNG/JPG) and presentation/final_results_table.md.

Usage:
    python ml/make_presentation_figures.py
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from roaddamage.config import REPO_ROOT  # noqa: E402

EV = REPO_ROOT / "outputs" / "evaluation"
OUT = REPO_ROOT / "presentation" / "figures"
FINAL = "yolo11n_rdd_full640"
RUNS = {"yolo11n_rdd": "Baseline YOLO11n\n(512 px, 25 ep)", "yolo11s_rdd": "YOLO11s\n(512 px, 25 ep)",
        FINAL: "Final YOLO11n\n(full640, deployed)"}
TRAIN_RUN_DIR = REPO_ROOT / "outputs" / "experiments" / "full640" / "runs" / FINAL


def load(p: Path) -> dict:
    return json.loads(p.read_text())


def copy(src: Path, name: str) -> None:
    if src.exists():
        shutil.copy2(src, OUT / name)
        print("copied ", name)
    else:
        print("missing", src)


def xai_bar() -> None:
    """Corrected deletion test (v2, Dec 2026 audit): curves over deletion fractions for both models."""
    runs = [("yolo11n_rdd", "Baseline"), (FINAL, "Final (deployed)")]
    methods = [("gradcam", "Grad-CAM (HiResCAM)", "#2563eb"), ("random_matched", "Random, box-matched", "#f59e0b"),
               ("eigencam", "EigenCAM", "#10b981"), ("random_global", "Random, global", "#9ca3af")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, (r, label) in zip(axes, runs):
        s = load(EV / r / "xai_v2" / "summary.json")
        fr = s["fractions"]
        for m, ml, c in methods:
            ys = [s["means"][f"{m}@{f}"]["region_score_rel_drop"] for f in fr]
            ax.errorbar([100 * f for f in fr], [y["mean"] for y in ys], color=c, marker="o", capsize=3, label=ml,
                        yerr=[[y["mean"] - y["ci95"][0] for y in ys], [y["ci95"][1] - y["mean"] for y in ys]])
        ax.set_xscale("log"); ax.set_xticks([1, 3, 5, 10, 20], ["1%", "3%", "5%", "10%", "20%"])
        ax.set_title(f"{label}: {s['detections']} detections, {s['images']} test images", fontsize=10)
        ax.set_xlabel("pixels greyed out (share of image)"); ax.grid(alpha=0.3); ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("relative drop of raw detection score"); axes[0].legend(fontsize=8)
    fig.suptitle("Deletion test v2 (95% CI over images): Grad-CAM >> global random and EigenCAM,\n"
                 "but a box-matched random control comes close: most of the effect is 'deleting inside the box'", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "xai_deletion_test.png", dpi=150)
    plt.close(fig)
    print("wrote   xai_deletion_test.png")


def confidence_bins() -> None:
    runs = [("yolo11n_rdd", "Baseline YOLO11n", "#93c5fd"), (FINAL, "Final YOLO11n (deployed)", "#2563eb")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for k, (r, label, c) in enumerate(runs):
        d = load(EV / r / "conf_analysis.json")
        bins = d["bins"]
        xs = [i + (k - 0.5) * 0.38 for i in range(len(bins))]
        axes[0].bar(xs, [b["n"] for b in bins], 0.38, color=c, label=f"{label} ({d['n_det']} detections)")
        prec = [b["precision"] if b["precision"] is not None else float("nan") for b in bins]
        axes[1].plot(range(len(bins)), prec, "o-", color=c, label=label)
    labels = [b["range"] for b in bins]
    axes[0].set_xticks(range(len(labels)), labels, fontsize=8); axes[0].set_title("Accepted detections per confidence range (conf >= 0.25)", fontsize=10)
    axes[1].set_xticks(range(len(labels)), labels, fontsize=8); axes[1].set_title("Precision per confidence range (IoU >= 0.5)", fontsize=10)
    axes[1].set_ylim(0, 1.05)
    for ax in axes:
        ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=8)
    fig.suptitle("Test split, 452 images. Ranges with <= 5 detections are not reliable.", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "confidence_ranges.png", dpi=150)
    plt.close(fig)
    print("wrote   confidence_ranges.png")


def results_table() -> None:
    m = {r: load(EV / r / "metrics.json") for r in RUNS}
    t = {r: load(EV / f"training_{r}.json") for r in RUNS}

    def op(r):
        return next(x for x in m[r]["operating_point"]["rows"] if x["class"] == "all")

    rows = [("Parameters", lambda r: f"{m[r]['model']['parameters_m']} M"),
            ("File size", lambda r: f"{m[r]['model']['size_mb']} MB"),
            ("mAP@50", lambda r: f"{m[r]['overall']['mAP50']:.4f}"),
            ("mAP@50:95", lambda r: f"{m[r]['overall']['mAP50_95']:.4f}"),
            ("Precision (best-F1 point)", lambda r: f"{m[r]['overall']['precision']:.4f}"),
            ("Recall (best-F1 point)", lambda r: f"{m[r]['overall']['recall']:.4f}"),
            ("P / R / F1 at conf 0.25", lambda r: f"{op(r)['precision']:.2f} / {op(r)['recall']:.2f} / {op(r)['f1']:.2f}"),
            ("Latency M1 GPU (MPS)", lambda r: f"{m[r]['latency']['mps']['mean_ms']} ms"),
            ("Latency M1 CPU", lambda r: f"{m[r]['latency']['cpu']['mean_ms']} ms"),
            ("Image size / epochs", lambda r: f"{t[r]['imgsz']} px / {t[r]['epochs_requested']}"),
            ("Training time (M1)", lambda r: f"{t[r]['train_time_min']:.0f} min")]
    classes = [c["class"] for c in m["yolo11n_rdd"]["per_class"]]
    for i, c in enumerate(classes):
        rows.append((f"mAP@50 {c.replace('_', ' ')}", lambda r, i=i: f"{m[r]['per_class'][i]['mAP50']:.4f}"))
    for i, c in enumerate(classes):
        rows.append((f"Recall@0.25 {c.replace('_', ' ')}", lambda r, c=c: (lambda x: f"{x['recall']:.2f} ({x['tp']}/{x['tp'] + x['fn']})")(next(y for y in m[r]["operating_point"]["rows"] if y["class"] == c))))

    md = ["| Metric (test split, 452 images / 795 boxes) | " + " | ".join(v.replace("\n", " ") for v in RUNS.values()) + " |",
          "|---|" + "---|" * len(RUNS)]
    md += [f"| {name} | " + " | ".join(fn(r) for r in RUNS) + " |" for name, fn in rows]
    (REPO_ROOT / "presentation" / "final_results_table.md").write_text("\n".join(md) + "\n")
    print("wrote   final_results_table.md")

    fig, ax = plt.subplots(figsize=(10, 0.42 * (len(rows) + 1) + 0.6))
    ax.axis("off")
    tab = ax.table(cellText=[[n] + [fn(r) for r in RUNS] for n, fn in rows],
                   colLabels=["Test split metric"] + list(RUNS.values()), loc="center", cellLoc="center")
    tab.auto_set_font_size(False)
    tab.set_fontsize(10)
    tab.scale(1, 1.4)
    for (row, col), cell in tab.get_celld().items():
        if row == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#e5e7eb")
        elif col == 3:
            cell.set_facecolor("#eff6ff")
        if row == 0:
            cell.set_height(cell.get_height() * 1.8)
    fig.tight_layout()
    fig.savefig(OUT / "final_results_table.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote   final_results_table.png")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    xai_bar()
    confidence_bins()
    results_table()
    n = EV / FINAL
    copy(EV / "model_comparison.png", "model_comparison.png")
    copy(n / "confusion_matrix_normalized.png", "final_confusion_matrix_normalized.png")
    copy(n / "BoxPR_curve.png", "final_PR_curve.png")
    copy(n / "BoxF1_curve.png", "final_F1_curve.png")
    copy(TRAIN_RUN_DIR / "results.png", "final_training_curves.png")
    copy(EV / "severity_metric_distribution.png", "severity_metric_distribution.png")
    pred, expl = REPO_ROOT / "outputs" / "predictions", REPO_ROOT / "outputs" / "explanations"
    for stem in ["India_005612", "Czech_002041", "India_004320", "India_006444", "Czech_000247"]:
        copy(pred / f"{stem}_panel.jpg", f"panel_{stem}.jpg")
    for k in (1, 2):
        copy(expl / "per_detection" / f"India_005612_det{k}.jpg", f"gradcam_India_005612_det{k}.jpg")
    for kind in ("tp", "fp", "fn"):
        files = sorted((n / "examples" / kind).glob("*.jpg"))
        if files:
            copy(files[0], f"example_{kind}_{files[0].name}")
    samples = sorted((EV / "dataset_samples").glob("*.jpg"))
    if samples:
        copy(samples[0], "dataset_ground_truth_example.jpg")
    print(f"\nFigures in {OUT}")


if __name__ == "__main__":
    main()
