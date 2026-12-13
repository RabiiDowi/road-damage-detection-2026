"""Slide figures, drawn only from the project's real data and evaluation files.
Run with the project venv:  .venv/bin/python submission/_build/make_figures.py"""
import json, random, shutil, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[2]; OUT = Path(__file__).parent / "assets"; OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(REPO / "ml/kaggle")); sys.path.insert(0, str(REPO / "ml/finalize")); sys.path.insert(0, str(REPO / "ml"))
from analyze_session import img_path, lbl_path, list_path
NAMES = ["longitudinal_crack", "transverse_crack", "alligator_crack", "pothole"]
CC = {"longitudinal_crack": "#2563eb", "transverse_crack": "#9333ea", "alligator_crack": "#ea580c", "pothole": "#dc2626"}
INK, MUTED, ORANGE, TEAL = "#1F2328", "#6B7280", "#E8730C", "#0F766E"
plt.rcParams.update({"font.family": "Arial", "font.size": 13, "axes.edgecolor": "#9CA3AF", "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})

# 1. Ground-truth examples, one held-out test image per training country, boxes coloured by class
def font(sz):
    for f in ["/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/Library/Fonts/Arial Bold.ttf"]:
        if Path(f).exists(): return ImageFont.truetype(f, sz)
    return ImageFont.load_default()
rng = random.Random(3); tiles = []
for lst, prefix, label in [("test_ci", "Czech", "Czech Republic"), ("test_ci", "India", "India"), ("test_japan", "Japan", "Japan"), ("test_us", "United_States", "United States")]:
    names = [n.strip() for n in list_path(lst).read_text().split() if n.startswith(prefix)]
    rng.shuffle(names)
    for n in names:   # an image with at least 2 different classes, for a richer example
        rows = [r.split() for r in lbl_path(n).read_text().splitlines() if r.strip()]
        if len({r[0] for r in rows}) >= 2 and len(rows) <= 6: break
    im = Image.open(img_path(n)).convert("RGB").resize((600, 600)); d = ImageDraw.Draw(im)
    for c, cx, cy, w, h in rows:
        cx, cy, w, h = (float(v) * 600 for v in (cx, cy, w, h)); col = CC[NAMES[int(c)]]
        d.rectangle([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], outline=col, width=5)
    d.rectangle([0, 0, 600, 46], fill=(31, 35, 40)); d.text((14, 9), label, fill="white", font=font(26))
    tiles.append((im, n))
grid = Image.new("RGB", (1210, 1210), "white")
for i, (im, n) in enumerate(tiles): grid.paste(im, ((i % 2) * 610, (i // 2) * 610))
grid.save(OUT / "dataset_examples.jpg", quality=92); print("dataset examples:", [n for _, n in tiles])

# 2. Reliability diagrams, raw vs calibrated (final model, held-out test)
rel = json.loads((REPO / "outputs/evaluation/final_model/reliability.json").read_text())
fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
for ax, (k, title) in zip(axes, [("pooled_CI_Japan_US", "Pooled CI + Japan + US test (in-domain)"), ("unseen_China_MotorBike", "China MotorBike (unseen country)")]):
    ax.plot([0, 1], [0, 1], ls="--", color="#9CA3AF", lw=1.5, label="perfect calibration")
    for s, col, lab in [("raw", "#9CA3AF", "raw YOLO score"), ("calibrated", ORANGE, "calibrated (per-class Platt)")]:
        b = rel[k][s]; ax.plot([x["mean_conf"] for x in b], [x["precision"] for x in b], "o-", color=col, lw=2.8, ms=7, label=lab)
    ax.set_xlim(0.15, 1); ax.set_ylim(0.15, 1); ax.set_xlabel("confidence shown"); ax.set_ylabel("fraction of detections correct")
    ax.set_title(title, fontsize=14, color=INK, loc="left", fontweight="bold"); ax.grid(color="#EEF0F3")
axes[0].legend(frameon=False, loc="upper left", fontsize=12)
fig.tight_layout(); fig.savefig(OUT / "reliability.png", dpi=200); plt.close(fig)

# 3. HiResCAM deletion curves (final model)
x = json.loads((REPO / "outputs/evaluation/yolo11s_rdd_expanded640/xai_v2/summary.json").read_text())
fr = x["fractions"]; fig, ax = plt.subplots(figsize=(7.2, 5.0))
for m, col, lab, lw in [("gradcam", ORANGE, "HiResCAM (top pixels)", 3.2), ("random_matched", INK, "Random, matched in-box share", 2.2),
                        ("random_global", "#9CA3AF", "Random, anywhere", 2.2), ("eigencam", TEAL, "EigenCAM (class-agnostic)", 2.2)]:
    ax.plot([f * 100 for f in fr], [x["means"][f"{m}@{f}"]["region_score_rel_drop"]["mean"] * 100 for f in fr], "o-", color=col, lw=lw, ms=7, label=lab)
ax.set_xscale("log"); ax.set_xticks([1, 3, 5, 10, 20]); ax.set_xticklabels(["1%", "3%", "5%", "10%", "20%"])
ax.set_xlabel("share of image pixels removed"); ax.set_ylabel("drop in the detection's score (%)"); ax.set_ylim(0, 105)
ax.grid(color="#EEF0F3"); ax.legend(frameon=False, fontsize=11.5, loc="center left", bbox_to_anchor=(0.3, 0.42))
fig.tight_layout(); fig.savefig(OUT / "xai_deletion.png", dpi=200); plt.close(fig)

# 4. Real app outputs (final model) for detection / heatmap examples
# (files written by the running app for real analyses of held-out images; report ids from the app database)
import urllib.request
st = REPO / "backend/storage"
def rep(rid): return json.loads(urllib.request.urlopen(f"http://localhost:8000/api/reports/{rid}").read())
for rid, tag in [(8, "japan"), (15, "cm")]:
    r = rep(rid)
    for key, name in [("image_url", "orig"), ("annotated_image_url", "det")]:
        shutil.copy(st / r[key].removeprefix("/media/"), OUT / f"app_{tag}_{name}.jpg")
    for d in r["detections"]:
        shutil.copy(st / d["explanation_image_url"].removeprefix("/media/"), OUT / f"app_{tag}_heat{d['index_in_image']}.jpg")
    print(rid, r["original_filename"], [(d["damage_type"], d["confidence"], d["raw_confidence"], d["severity"]) for d in r["detections"]])

# Screenshot crops (screens captured from the running app with headless Chrome at 2x)
S = OUT / "shots"
crops = {"dashboard": (0, 0, 2880, 1080), "report_japan": (290, 320, 2590, 1880), "map": (40, 140, 2780, 1720),
         "performance": (0, 150, 2880, 1960)}
for n, box in crops.items():
    Image.open(S / f"{n}.png").convert("RGB").crop(box).save(OUT / f"ui_{n}.jpg", quality=90)
# ui_mobile.jpg is captured in the in-app browser at a true 375 px viewport (headless Chrome enforces a wider minimum window)
print("ok")
