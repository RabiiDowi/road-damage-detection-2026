"""Deletion test for the explanation heatmaps (v2, corrected and extended).

Question: do the pixels a heatmap ranks highest carry the evidence the detector uses for *that*
detection? For each detection on the first N test images (with at least one detection at the
deployed threshold) and for each deletion fraction k in {1, 3, 5, 10, 20}% of the image:

  1. rank pixels by a heatmap and grey out (value 114) exactly k% of the image.
     Ties (e.g. the many exact zeros of a HiResCAM map) are broken randomly, so exactly k% is
     removed. [v1 used `hm >= quantile(hm, 1-k)`, which deleted the WHOLE image whenever more than
     (1-k) of the map was zero; see ml/experiments/legacy/evaluate_explainability_v1.py.]
  2. heatmaps compared:
       gradcam          the per-detection HiResCAM-style map used by the app ("Grad-CAM")
       eigencam         gradient-free, class-agnostic baseline (one map per image)
       random_global    a smooth random map (one per image; 3 draws averaged)
       random_matched   a smooth random map that deletes the SAME number of pixels inside and outside
                        the detection box as gradcam does (3 draws averaged). This is the strong
                        control: it asks whether gradcam picks the right pixels *within* the box,
                        not merely "pixels in the box".
  3. re-run the model and record, for the original detection:
       raw scores (no NMS, no confidence cut-off):
         anchor_score   class probability of the same raw anchor that produced the detection
         region_score   max class probability over all anchors whose box has IoU >= 0.5 with it
       post-NMS outputs (model.predict at conf 0.001):
         post_score     best same-class confidence with IoU >= 0.3 (0 if none)
         loc_iou        IoU of the best-overlapping same-class box (0 if none) - localisation change
         gone_deployed  1 if no same-class box with IoU >= 0.5 and conf >= 0.25 remains
                        (the detection disappears from the app's output)
         gone_v1        1 if no same-class box with IoU >= 0.3 and conf >= 0.01 remains (v1 definition)
Relative drops are 1 - after/before. Statistics: means with 95% CIs from a bootstrap over images
(detections in one image are correlated); paired gradcam-vs-control differences with an
image-level bootstrap CI and a Wilcoxon signed-rank test.

This measures model-faithfulness (does the map point at what the model uses), not whether the
model is right, and deletion with grey pixels is itself an out-of-distribution perturbation.

Usage:
    python ml/evaluate_explainability.py                                   # deployed model
    python ml/evaluate_explainability.py --weights models/yolo11n_rdd.pt --imgsz 512
Writes outputs/evaluation/<weights stem>/xai_v2/{deletion_long.csv, summary.json, deletion_curves.png}
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from roaddamage.config import load_config, resolve_path  # noqa: E402
from roaddamage.detector import RoadDamageDetector  # noqa: E402
from roaddamage.explainability import YOLOExplainer, _box_iou  # noqa: E402
from evaluate import iou_matrix  # noqa: E402

FRACS = (0.01, 0.03, 0.05, 0.10, 0.20)
METHODS = ("gradcam", "eigencam", "random_global", "random_matched")
GREY = 114


def random_map(shape, rng) -> np.ndarray:
    h, w = shape[:2]
    small = rng.random((max(2, h // 32), max(2, w // 32))).astype(np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def topk_mask(hm: np.ndarray, frac: float, rng) -> np.ndarray:
    """Boolean mask of exactly round(frac * H * W) pixels with the highest heatmap value (random tie-break)."""
    flat = hm.ravel()
    n = int(round(frac * flat.size))
    order = np.lexsort((rng.random(flat.size), -flat))      # primary key: -hm, ties: random
    m = np.zeros(flat.size, bool)
    m[order[:n]] = True
    return m.reshape(hm.shape)


def matched_random_mask(ref: np.ndarray, box, rng) -> np.ndarray:
    """Random smooth mask with the same pixel count inside and outside `box` as the reference mask."""
    h, w = ref.shape
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    inbox = np.zeros((h, w), bool)
    inbox[y1:y2, x1:x2] = True
    n_in, n_out = int((ref & inbox).sum()), int((ref & ~inbox).sum())
    rm = random_map(ref.shape, rng).ravel()
    tie = rng.random(rm.size)
    out = np.zeros(rm.size, bool)
    for region, n in ((inbox.ravel(), n_in), (~inbox.ravel(), n_out)):
        idx = np.flatnonzero(region)
        if n:
            out[idx[np.lexsort((tie[idx], -rm[idx]))[:n]]] = True
    return out.reshape(h, w)


class Scorer:
    def __init__(self, det: RoadDamageDetector, exp: YOLOExplainer):
        self.det, self.exp = det, exp

    def __call__(self, img: np.ndarray, targets: list[dict]) -> list[dict]:
        """Score every target detection (dict with bbox, class_id, anchor) on image `img`."""
        boxes, probs, (r, l, t) = self.exp.raw_forward(img)
        post, _ = self.det.predict(img, conf=0.001)
        res = []
        for d in targets:
            c = d["class_id"]
            bx = self.exp._det_to_lb(d["bbox"], r, l, t)
            iou_raw = _box_iou(boxes, bx)
            region = probs[c][iou_raw >= 0.5]
            same = [x for x in post if x["class_id"] == c]
            if same:
                ious = iou_matrix(np.array([d["bbox"]]), np.array([x["bbox"] for x in same]))[0]
                # raw model scores (the displayed confidence may be calibrated); "kept" uses the app's own
                # operating threshold for this class (per-class thresholds when the model ships them)
                confs = np.array([x.get("raw_confidence", x["confidence"]) for x in same])
                thr = self.det.calibration["_thr"].get(c, self.det.conf) if self.det.uses_class_thresholds else self.det.conf
                post_score = float(confs[ious >= 0.3].max()) if (ious >= 0.3).any() else 0.0
                loc_iou = float(ious.max())
                kept = bool(((ious >= 0.5) & (confs >= thr)).any())
                v1 = bool(((ious >= 0.3) & (confs >= 0.01)).any())
            else:
                post_score, loc_iou, kept, v1 = 0.0, 0.0, False, False
            res.append({"anchor_score": float(probs[c, d["anchor"]]),
                        "region_score": float(region.max()) if len(region) else 0.0,
                        "post_score": post_score, "loc_iou": loc_iou,
                        "gone_deployed": float(not kept), "gone_v1": float(not v1)})
        return res


def cluster_boot(df, col, B=2000, seed=0):
    """Mean of `col` with a 95% CI from resampling images (clusters)."""
    rng = np.random.default_rng(seed)
    g = df.groupby("image")[col]
    sums, cnts = g.sum().to_numpy(), g.count().to_numpy()
    idx = rng.integers(0, len(sums), (B, len(sums)))
    boots = sums[idx].sum(1) / cnts[idx].sum(1)
    return round(float(sums.sum() / cnts.sum()), 4), [round(float(np.percentile(boots, 2.5)), 4),
                                                      round(float(np.percentile(boots, 97.5)), 4)]


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default=cfg["model"]["default_weights"])
    ap.add_argument("--imgsz", type=int, default=None, help="inference size (default: config)")
    ap.add_argument("--images", type=int, default=40)
    ap.add_argument("--draws", type=int, default=3, help="random-map draws per control (averaged)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import pandas as pd
    from scipy.stats import wilcoxon

    det = RoadDamageDetector(str(resolve_path(args.weights)), imgsz=args.imgsz)
    exp = YOLOExplainer(det.model, imgsz=det.imgsz, method="gradcam")
    score = Scorer(det, exp)
    rng = np.random.default_rng(args.seed)
    files = sorted((resolve_path(cfg["paths"]["processed_data"]) / "images" / "test").glob("*.jpg"))
    rows, used = [], 0
    for f in files:
        if used >= args.images:
            break
        img = cv2.imread(str(f))
        dets, _ = det.predict(img)
        if not dets:
            continue
        used += 1
        gcams = exp.gradcam(img, dets)
        ecam = exp.eigencam(img)
        targets = [{"bbox": d["bbox"], "class_id": int(d["class_id"]), "anchor": g.anchor_index}
                   for d, g in zip(dets, gcams)]
        base = score(img, targets)
        per_img = {}                                   # image-level maps: (method, frac) -> list over draws
        for frac in FRACS:
            for name, maps in (("eigencam", [ecam]), ("random_global", [random_map(img.shape, rng) for _ in range(args.draws)])):
                outs = []
                for hm in maps:
                    pert = img.copy(); pert[topk_mask(hm, frac, rng)] = GREY
                    outs.append(score(pert, targets))
                per_img[(name, frac)] = outs
        for k, (d, g) in enumerate(zip(dets, gcams)):
            b0 = base[k]
            for frac in FRACS:
                gm = topk_mask(g.heatmap, frac, rng)
                x1, y1, x2, y2 = (int(round(v)) for v in d["bbox"])
                res = {"gradcam": [score(np.where(gm[..., None], GREY, img).astype(np.uint8), [targets[k]])[0]],
                       "random_matched": [score(np.where(matched_random_mask(gm, d["bbox"], rng)[..., None], GREY, img)
                                                .astype(np.uint8), [targets[k]])[0] for _ in range(args.draws)],
                       "eigencam": [o[k] for o in per_img[("eigencam", frac)]],
                       "random_global": [o[k] for o in per_img[("random_global", frac)]]}
                for m, outs in res.items():
                    row = {"image": f.name, "det": k, "class": d["class_name"], "conf": d.get("raw_confidence", d["confidence"]),
                           "method": m, "frac": frac, "draws": len(outs),
                           "gradcam_mask_in_box_share": float(gm[max(0, y1):y2, max(0, x1):x2].sum() / gm.sum()),
                           "heatmap_mass_in_box": g.energy_in_box}
                    for key in ("anchor_score", "region_score", "post_score", "loc_iou", "gone_deployed", "gone_v1"):
                        row[key] = float(np.mean([o[key] for o in outs]))
                    for key in ("anchor_score", "region_score", "post_score"):
                        row[f"{key}_before"] = b0[key]
                        row[f"{key}_rel_drop"] = 1 - row[key] / b0[key] if b0[key] > 0 else 0.0
                    rows.append(row)
        print(f"{used}/{args.images} {f.name}: {len(dets)} detections", flush=True)

    df = pd.DataFrame(rows)
    out = resolve_path(cfg["paths"]["evaluation_dir"]) / Path(args.weights).stem / "xai_v2"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "deletion_long.csv", index=False)

    metrics = ("region_score_rel_drop", "anchor_score_rel_drop", "post_score_rel_drop", "loc_iou",
               "gone_deployed", "gone_v1")
    summary = {"weights": args.weights, "imgsz": det.imgsz, "images": used,
               "detections": int(df[df.method == "gradcam"].groupby(["image", "det"]).ngroups),
               "fractions": list(FRACS), "random_draws": args.draws,
               "ci": "95% bootstrap over images (2000 resamples)",
               "means": {}, "paired_gradcam_minus_control": {}}
    for m in METHODS:
        for frac in FRACS:
            sub = df[(df.method == m) & (df.frac == frac)]
            summary["means"][f"{m}@{frac}"] = {k: dict(zip(("mean", "ci95"), cluster_boot(sub, k))) for k in metrics}
    g = df[df.method == "gradcam"].set_index(["image", "det", "frac"])
    for ctrl in ("eigencam", "random_global", "random_matched"):
        c = df[df.method == ctrl].set_index(["image", "det", "frac"])
        for frac in FRACS:
            res = {}
            for k in ("region_score_rel_drop", "anchor_score_rel_drop", "gone_deployed"):
                diff = (g[k] - c[k]).xs(frac, level="frac").reset_index().rename(columns={k: "d"})
                mean, ci = cluster_boot(diff, "d")
                nz = diff["d"][diff["d"].abs() > 1e-9]
                p = float(wilcoxon(nz).pvalue) if len(nz) >= 10 else None
                res[k] = {"mean_diff": mean, "ci95": ci, "wilcoxon_p": None if p is None else float(f"{p:.3g}"),
                          "gradcam_higher": int((diff["d"] > 1e-9).sum()), "ties": int((diff["d"].abs() <= 1e-9).sum()),
                          "gradcam_lower": int((diff["d"] < -1e-9).sum())}
            summary["paired_gradcam_minus_control"][f"vs_{ctrl}@{frac}"] = res
    gg = df[(df.method == "gradcam")].groupby("frac")["gradcam_mask_in_box_share"].mean()
    summary["gradcam_deleted_pixels_inside_box_share"] = {str(k): round(float(v), 4) for k, v in gg.items()}
    summary["heatmap_mass_in_box_mean"] = round(float(df[(df.method == "gradcam") & (df.frac == FRACS[0])]
                                                      ["heatmap_mass_in_box"].mean()), 4)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
    labels = {"gradcam": "Grad-CAM (HiResCAM)", "eigencam": "EigenCAM", "random_global": "Random (global)",
              "random_matched": "Random (box-matched)"}
    for ax, (k, title) in zip(axs, (("region_score_rel_drop", "Relative drop of raw region score"),
                                    ("gone_deployed", "Detection no longer reported (conf 0.25)"),
                                    ("loc_iou", "IoU of best same-class box after deletion"))):
        for m in METHODS:
            ys = [summary["means"][f"{m}@{fr}"][k] for fr in FRACS]
            ax.errorbar([100 * fr for fr in FRACS], [y["mean"] for y in ys],
                        yerr=np.array([[y["mean"] - y["ci95"][0], y["ci95"][1] - y["mean"]] for y in ys]).T,
                        marker="o", capsize=3, label=labels[m])
        ax.set_xlabel("pixels deleted (% of image)"); ax.set_title(title); ax.grid(alpha=0.3)
    axs[0].legend()
    fig.suptitle(f"Deletion test v2: {Path(args.weights).name} ({summary['detections']} detections, {used} test images; 95% CI over images)")
    fig.tight_layout(); fig.savefig(out / "deletion_curves.png", dpi=130)
    print(json.dumps({k: summary["means"][f"{k}@0.1"]["region_score_rel_drop"] for k in METHODS}, indent=1))


if __name__ == "__main__":
    main()
