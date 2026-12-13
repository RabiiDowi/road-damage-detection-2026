"""Report figures (300 dpi), drawn only from the project's evaluation files and real app outputs.
Run with the project venv:  .venv/bin/python submission/_build/report_figures.py"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
A = Path(__file__).parent / "assets"
OUT = Path(__file__).parent / "report_figures"
OUT.mkdir(exist_ok=True)
J = lambda p: json.loads((REPO / p).read_text())  # noqa: E731
INK, MUTED, GRID, ORANGE, TEAL, SLATE, LIGHT = "#1F2328", "#6B7280", "#E5E7EB", "#D9690B", "#0F766E", "#475569", "#CBD5E1"
CLS = ["Longitudinal", "Transverse", "Alligator", "Pothole"]
KEYS = ["longitudinal_crack", "transverse_crack", "alligator_crack", "pothole"]
plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.edgecolor": "#9CA3AF", "axes.labelcolor": INK, "axes.titlesize": 9.5,
                     "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03})


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)


# ---- Figure: system architecture --------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.5, 3.1))
ax.set_xlim(-1, 101.5); ax.set_ylim(-1, 48); ax.axis("off")


def box(x, y, w, h, title, sub, fc="#F3F4F6", ec="#9CA3AF", tc=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2", fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="top", fontsize=7.2, fontweight="bold", color=tc)
    ax.text(x + w / 2, y + h - 7.0, sub, ha="center", va="top", fontsize=6.0, color=tc if tc != INK else SLATE, linespacing=1.25)


def arrow(p, q, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=9, lw=1.0, color=SLATE, ls=ls, shrinkA=0, shrinkB=0))


W, H, Y = 18.0, 15, 28
xs = [0.0, 20.5, 41.0, 61.5, 82.0]
box(xs[0], Y, W, H, "Input", "road photo\n(upload or camera)\noptional GPS")
box(xs[1], Y, W, H, "YOLO11s detector", "640 px letterbox\n4 damage classes\nNMS IoU 0.5, conf 0.25", fc="#FDEBD8", ec=ORANGE)
box(xs[2], Y, W, H, "Calibration", "per-class Platt\nscaling of each\nraw score")
box(xs[3], Y, W, H, "Severity + action", "size rules (p50/p85)\ncluster escalation\nrecommendation table")
box(xs[4], Y, W, H, "Persistence", "SQLite report\n+ image files\nREST API (FastAPI)")
for i in range(4):
    arrow((xs[i] + W + 0.4, Y + H / 2), (xs[i + 1] - 0.4, Y + H / 2))
box(xs[1], 4, W, 15, "HiResCAM", "gradient x activation\nof each detection's\nclass logit (P3-P5)", fc="#E6F2F0", ec=TEAL)
arrow((xs[1] + W / 2, Y - 0.4), (xs[1] + W / 2, 19.4))
ax.plot([xs[1] + W + 0.4, xs[4] + W * 0.3], [11.5, 11.5], color=SLATE, lw=1.0)
arrow((xs[4] + W * 0.3, 11.5), (xs[4] + W * 0.3, Y - 0.4))
ax.text(xs[3] + W / 2, 12.6, "one heatmap per detection", ha="center", fontsize=6.7, color=MUTED, style="italic")
ax.text(xs[4] + W * 0.72, 6.0, "React interface\nDashboard, Analyze,\nReport, Map, History,\nModel page", ha="center", va="center", fontsize=6.7, color="white",
        bbox=dict(boxstyle="round,pad=0.55,rounding_size=0.9", fc=INK, ec=INK))
arrow((xs[4] + W * 0.72, Y - 0.4), (xs[4] + W * 0.72, 12.2))
save(fig, "fig_architecture.png")

# ---- Figure: dataset examples ------------------------------------------------------------------
Image.open(A / "dataset_examples.jpg").save(OUT / "fig_dataset_examples.jpg", quality=95)

# ---- Figure: development progression on each fixed test set --------------------------------------
S4 = J("outputs/evaluation/kaggle_session4/session_analysis.json")
S1U = J("outputs/evaluation/unseen_s1/session_analysis.json")
ss, loc = S4["seed_stats"], S4["local"]
b1 = lambda t: sum(loc[f"B1_japan640_rfs_s{i}"][t]["mAP50"] for i in range(3)) / 3  # noqa: E731
stages = ["A0\nCI baseline\n512 px", "A4\nCI full\n640 px + RFS", "B1\n+ Japan\n(3 seeds)", "B2\n+ US\n(2 seeds)", "C1\nYOLO11s\n(2 seeds)"]
series = {
    "Czech + India test": [ss["A0_baseline512"]["test_ci"]["mAP50"]["mean"], ss["A4_full640_rfs"]["test_ci"]["mAP50"]["mean"], b1("test_ci"),
                           ss["B2_us640_rfs"]["test_ci"]["mAP50"]["mean"], ss["C1_us640_11s_rfs"]["test_ci"]["mAP50"]["mean"]],
    "Japan test": [ss["A0_baseline512"]["test_japan"]["mAP50"]["mean"], ss["A4_full640_rfs"]["test_japan"]["mAP50"]["mean"], b1("test_japan"),
                   ss["B2_us640_rfs"]["test_japan"]["mAP50"]["mean"], ss["C1_us640_11s_rfs"]["test_japan"]["mAP50"]["mean"]],
    "US test": [S1U["local"]["A0_baseline512_s0"]["test_us"]["mAP50"], S1U["local"]["A4_full640_rfs_s0"]["test_us"]["mAP50"], b1("test_us"),
                ss["B2_us640_rfs"]["test_us"]["mAP50"]["mean"], ss["C1_us640_11s_rfs"]["test_us"]["mAP50"]["mean"]],
    "China MotorBike (never trained on)": [S1U["local"]["A0_baseline512_s0"]["test_unseen_cm"]["mAP50"], S1U["local"]["A4_full640_rfs_s0"]["test_unseen_cm"]["mAP50"],
                                           b1("test_unseen_cm"), ss["B2_us640_rfs"]["test_unseen_cm"]["mAP50"]["mean"], ss["C1_us640_11s_rfs"]["test_unseen_cm"]["mAP50"]["mean"]],
}
cols = [SLATE, "#94A3B8", ORANGE, TEAL]
fig, ax = plt.subplots(figsize=(6.5, 2.9))
w = 0.2
for k, (name, vals) in enumerate(series.items()):
    xs_ = [i + (k - 1.5) * w for i in range(5)]
    bars = ax.bar(xs_, vals, w * 0.92, color=cols[k], label=name)
    for x, v in zip(xs_, vals):
        ax.text(x, v + 0.008, f"{v:.2f}", ha="center", va="bottom", fontsize=5.6, color=INK, rotation=90)
ax.set_xticks(range(5)); ax.set_xticklabels(stages, fontsize=7.4)
ax.set_ylabel("mAP@0.5"); ax.set_ylim(0, 0.75); ax.yaxis.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.legend(ncol=4, fontsize=6.9, loc="upper left", bbox_to_anchor=(0, 1.1))
save(fig, "fig_progression.png")

# ---- Figure: validation-based model selection -----------------------------------------------------
V4 = J("outputs/evaluation/kaggle_session4_val/session_analysis.json")["local"]
runs = [("B1 s0", "B1_japan640_rfs_s0"), ("B1 s1", "B1_japan640_rfs_s1"), ("B1 s2", "B1_japan640_rfs_s2"), ("B2 s0", "B2_us640_rfs_s0"),
        ("B2 s1", "B2_us640_rfs_s1"), ("B3 768 px", "B3_us768_rfs_s0"), ("C1 s0", "C1_us640_11s_rfs_s0"), ("C1 s1", "C1_us640_11s_rfs_s1")]
vals = [round(V4[k]["val_b2"]["mAP50"], 3) for _, k in runs]
# B3: the local MPS re-evaluation gives 0.6035; the Session 3 CUDA evaluation, quoted throughout the report, gives 0.604
vals[5] = 0.604
fig, ax = plt.subplots(figsize=(6.5, 2.4))
colors = [ORANGE if l.startswith("C1") else LIGHT if l.startswith("B1") else "#94A3B8" for l, _ in runs]
ax.bar(range(len(runs)), vals, 0.62, color=colors, edgecolor=[INK if l == "C1 s1" else "none" for l, _ in runs], linewidth=1.1)
for i, v in enumerate(vals):
    ax.text(i, v + 0.002, f"{v:.3f}", ha="center", va="bottom", fontsize=7.2)
ax.set_xticks(range(len(runs))); ax.set_xticklabels([l for l, _ in runs], fontsize=7.6)
ax.set_ylim(0.50, 0.63); ax.set_ylabel("val_b2 mAP@0.5"); ax.yaxis.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.text(len(runs) - 1, 0.623, "selected", ha="center", fontsize=7, color=INK, fontweight="bold")
save(fig, "fig_selection.png")

# ---- Figure: training curves of the final model -------------------------------------------------
rows = list(csv.DictReader(open(REPO / "outputs/kaggle/rdd-auto/latest-20261211-161427/runs/C1_us640_11s_rfs_s1/results.csv")))
ep = [int(r["epoch"]) for r in rows]
f = lambda r: 0.1 * float(r["metrics/mAP50(B)"]) + 0.9 * float(r["metrics/mAP50-95(B)"])  # noqa: E731
best = max(rows, key=f)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.5, 2.3))
for key, lab, col in [("train/box_loss", "train box", SLATE), ("train/cls_loss", "train cls", ORANGE), ("val/box_loss", "val box", "#94A3B8"), ("val/cls_loss", "val cls", TEAL)]:
    a1.plot(ep, [float(r[key]) for r in rows], color=col, lw=1.2, ls="--" if key.startswith("val") else "-", label=lab)
a1.set_xlabel("epoch"); a1.set_ylabel("loss"); a1.legend(fontsize=6.8, ncol=2); a1.yaxis.grid(color=GRID, lw=0.6)
a2.plot(ep, [float(r["metrics/mAP50(B)"]) for r in rows], color=ORANGE, lw=1.3, label="mAP@0.5")
a2.plot(ep, [float(r["metrics/mAP50-95(B)"]) for r in rows], color=SLATE, lw=1.3, label="mAP@0.5:0.95")
a2.axvline(int(best["epoch"]), color=INK, lw=0.8, ls=":")
a2.text(int(best["epoch"]) - 1, 0.42, f"best.pt\n(epoch {best['epoch']})", fontsize=6.6, ha="right")
a2.set_xlabel("epoch"); a2.set_ylabel("val_b2 metric (training-time validator)"); a2.set_ylim(0, 0.7)
a2.legend(fontsize=6.6, loc="lower center", ncol=2); a2.yaxis.grid(color=GRID, lw=0.6)
fig.tight_layout(w_pad=2.0)
save(fig, "fig_training_curves.png")

# ---- Figure: per-class results in-domain vs unseen country --------------------------------------
EV = J("outputs/evaluation/final_model/final_evaluation.json")
PO = EV["pooled_CI_Japan_US"]["final_operating_point"]
UO = EV["unseen_China_MotorBike"]["final_operating_point"]
fig, axs = plt.subplots(1, 3, figsize=(6.5, 2.25), sharey=True)
for ax, (m, title) in zip(axs, [("P", "Precision"), ("R", "Recall"), ("AP50", "AP@0.5")]):
    xi = range(5)
    pv = [PO[k][m] for k in KEYS] + [PO["overall"][m]]
    uv = [UO[k][m] for k in KEYS] + [UO["overall"][m]]
    ax.bar([i - 0.19 for i in range(5)], pv, 0.36, color=SLATE, label="pooled in-domain test")
    ax.bar([i + 0.19 for i in range(5)], uv, 0.36, color=ORANGE, label="China MotorBike (unseen)")
    ax.set_xticks(range(5)); ax.set_xticklabels(["Long.", "Trans.", "Allig.", "Pothole", "All"], fontsize=7, rotation=0)
    ax.set_title(title, fontsize=8.8, fontweight="bold", color=INK); ax.yaxis.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.set_ylim(0, 0.85)
axs[0].legend(fontsize=6.6, loc="upper left")
fig.tight_layout(w_pad=0.8)
save(fig, "fig_per_class_domain.png")

# ---- Figure: reliability diagrams --------------------------------------------------------------
rel = J("outputs/evaluation/final_model/reliability.json")
fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.9))
for ax, (k, title, ece) in zip(axes, [("pooled_CI_Japan_US", "(a) Pooled in-domain test", PO["overall"]),
                                       ("unseen_China_MotorBike", "(b) China MotorBike (unseen)", UO["overall"])]):
    ax.plot([0, 1], [0, 1], ls="--", color="#9CA3AF", lw=0.9, label="perfect calibration")
    for s, col, lab, e in [("raw", "#94A3B8", "raw score", ece["ECE_raw"]), ("calibrated", ORANGE, "calibrated", ece["ECE_cal"])]:
        b = rel[k][s]
        ax.plot([x["mean_conf"] for x in b], [x["precision"] for x in b], "o-", color=col, lw=1.4, ms=3.5, label=f"{lab} (ECE {e:.3f})")
    ax.set_xlim(0.2, 1); ax.set_ylim(0.0, 1); ax.set_xlabel("mean confidence in bin"); ax.set_ylabel("precision in bin")
    ax.set_title(title, loc="left", fontsize=8.8, fontweight="bold", color=INK); ax.grid(color=GRID, lw=0.6); ax.legend(fontsize=6.8, loc="upper left")
fig.tight_layout(w_pad=2)
save(fig, "fig_reliability.png")

# ---- Figure: deletion test ---------------------------------------------------------------------
x = J("outputs/evaluation/yolo11s_rdd_expanded640/xai_v2/summary.json")
fr = x["fractions"]
fig, ax = plt.subplots(figsize=(4.6, 2.8))
for m, col, lab, lw in [("gradcam", ORANGE, "HiResCAM (highest-ranked pixels)", 1.8), ("random_matched", INK, "random, matched in-box share", 1.2),
                        ("random_global", "#94A3B8", "random, whole image", 1.2), ("eigencam", TEAL, "EigenCAM (class-agnostic)", 1.2)]:
    ax.plot([v * 100 for v in fr], [x["means"][f"{m}@{v}"]["region_score_rel_drop"]["mean"] * 100 for v in fr], "o-", color=col, lw=lw, ms=3.5, label=lab)
ax.set_xscale("log"); ax.set_xticks([1, 3, 5, 10, 20]); ax.set_xticklabels(["1", "3", "5", "10", "20"])
ax.set_xlabel("pixels removed (% of image, log scale)"); ax.set_ylabel("relative drop of region score (%)"); ax.set_ylim(0, 105)
ax.grid(color=GRID, lw=0.6); ax.legend(fontsize=6.8, loc="center right")
save(fig, "fig_deletion.png")


# ---- Image panels ------------------------------------------------------------------------------
def panel(files, labels, name, h=520):
    ims = [Image.open(A / f).convert("RGB") for f in files]
    ims = [im.resize((int(im.width * h / im.height), h), Image.LANCZOS) for im in ims]
    gap = 12
    W_ = sum(im.width for im in ims) + gap * (len(ims) - 1)
    out = Image.new("RGB", (W_, h), "white")
    x0 = 0
    for im in ims:
        out.paste(im, (x0, 0)); x0 += im.width + gap
    out.save(OUT / name, quality=94)


panel(["app_japan_orig.jpg", "app_japan_det.jpg", "app_cm_det.jpg"], None, "fig_detections.jpg")
ims = [Image.open(A / f).convert("RGB").resize((640, 640), Image.LANCZOS) for f in ["app_japan_heat2.jpg", "app_japan_heat1.jpg", "app_cm_heat1.jpg", "app_cm_heat2.jpg"]]
g = Image.new("RGB", (640 * 2 + 14, 640 * 2 + 14), "white")
for i, im in enumerate(ims):
    g.paste(im, ((i % 2) * 654, (i // 2) * 654))
g.save(OUT / "fig_hirescam.jpg", quality=93)
for f in ["ui_report_japan.jpg", "ui_map.jpg", "ui_dashboard.jpg", "ui_performance.jpg"]:
    Image.open(A / f).convert("RGB").save(OUT / f"fig_{f}", quality=92)
top = Image.open(A / "ui_report_japan.jpg").convert("RGB"); bot = Image.open(A / "ui_map.jpg").convert("RGB")
bot = bot.resize((top.width, int(bot.height * top.width / bot.width)), Image.LANCZOS)
comb = Image.new("RGB", (top.width, top.height + bot.height + 40), "white"); comb.paste(top, (0, 0)); comb.paste(bot, (0, top.height + 40))
comb.save(OUT / "fig_ui_combined.jpg", quality=90)
print("figures:", sorted(p.name for p in OUT.iterdir()))
