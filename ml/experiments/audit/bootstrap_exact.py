"""Paired bootstrap baseline vs final using EXACTLY the headline-metric conventions.

Why: the earlier bootstrap (ml/experiments/full640/bootstrap_compare.py) re-implemented prediction and
matching (model.predict with NMS IoU 0.5, per-image letterbox, greedy confidence-ordered IoU-0.5 matching).
Its full-test point estimates (0.3408 / 0.4344 mAP@50) did not equal the headline Ultralytics values
(0.343 / 0.417), so its +0.091 was not an interval around the reported +0.074.

Here:
* mAP@50 and mAP@50:95 come from the per-image match arrays (tp at 10 IoU thresholds, conf, class) that
  the Ultralytics validator itself produces inside the same model.val() call evaluate.py makes
  (conf 0.001, NMS IoU 0.6, batch 8, rect). Re-aggregating them with ap_per_class must reproduce
  metrics.json exactly - checked before resampling.
* P / R / F1 at the deployment threshold use evaluate.py's own operating-point procedure
  (model.predict, conf 0.25, NMS IoU from config, greedy class-aware IoU-0.5 matching) and must
  reproduce the TP/FP/FN counts in metrics.json exactly.
* Resampling units: (a) images; (b) 25-frame groups (country, frame index // 25), the unit used to
  keep splits leakage-free - neighbouring frames are correlated, so (b) is the more honest interval.
Usage: python ml/experiments/audit/bootstrap_exact.py [--B 2000]
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path
import cv2, numpy as np
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "ml"))
from evaluate import match, load_gt  # noqa: E402
from ultralytics import YOLO  # noqa: E402
from ultralytics.utils import metrics as um  # noqa: E402
from ultralytics.utils.metrics import ap_per_class  # noqa: E402

MODELS = {"baseline": ("models/yolo11n_rdd.pt", 512, "data/processed/rdd_subset", "yolo11n_rdd"),
          "final": ("models/yolo11n_rdd_full640.pt", 640, "data/processed/rdd_full640", "yolo11n_rdd_full640")}
NMS_IOU_DEPLOY = 0.5   # config inference.iou_threshold (identical in baseline512 and deployed config)


def group_of(name: str) -> tuple:
    stem = Path(name).stem
    digits = "".join(ch for ch in stem if ch.isdigit())
    return stem.split("_")[0], int(digits) // 25


def collect(weights, imgsz, data_root):
    captured = {}
    orig = um.DetMetrics.update_stats

    def hook(self, stat):
        captured[Path(stat["im_name"]).name] = {k: np.array(stat[k]).copy() for k in ("tp", "conf", "pred_cls", "target_cls")}
        return orig(self, stat)
    um.DetMetrics.update_stats = hook
    try:
        model = YOLO(str(REPO / weights))
        v = model.val(data=str(REPO / data_root / "data.yaml"), split="test", imgsz=imgsz, batch=8, conf=0.001,
                      iou=0.6, device="mps", plots=False, verbose=False,
                      project="/tmp/roaddamage_bootstrap_exact", name="v", exist_ok=True)
    finally:
        um.DetMetrics.update_stats = orig
    direct = {"mAP50": float(v.box.map50), "mAP50_95": float(v.box.map)}
    op = {}
    for f in sorted((REPO / data_root / "images/test").glob("*.jpg")):
        img = cv2.imread(str(f)); h, w = img.shape[:2]
        r = model.predict(img, conf=0.25, iou=NMS_IOU_DEPLOY, imgsz=imgsz, device="mps", verbose=False)[0]
        n = len(r.boxes)
        pb = r.boxes.xyxy.cpu().numpy() if n else np.zeros((0, 4))
        pc = r.boxes.cls.cpu().numpy().astype(int) if n else np.zeros(0, int)
        pf = r.boxes.conf.cpu().numpy() if n else np.zeros(0)
        gb, gc = load_gt(REPO / data_root / "labels/test" / f"{f.stem}.txt", w, h)
        tp, used = match(pb, pc, pf, gb, gc)
        op[f.name] = (np.bincount(pc[tp], minlength=4), np.bincount(pc[~tp], minlength=4), np.bincount(gc[~used], minlength=4))
    return captured, op, direct


def stats(cap, op, names):
    tp = np.concatenate([cap[n]["tp"] for n in names]); conf = np.concatenate([cap[n]["conf"] for n in names])
    pc = np.concatenate([cap[n]["pred_cls"] for n in names]); gt = np.concatenate([cap[n]["target_cls"] for n in names])
    ap = ap_per_class(tp, conf, pc, gt)[5]                      # (n_classes_present, 10)
    T = sum(op[n][0] for n in names); F = sum(op[n][1] for n in names); N = sum(op[n][2] for n in names)
    t, fp, fn = T.sum(), F.sum(), N.sum()
    P = t / (t + fp) if t + fp else 0.0; R = t / (t + fn) if t + fn else 0.0
    return {"mAP50": float(ap[:, 0].mean()), "mAP50_95": float(ap.mean()), "P@0.25": P, "R@0.25": R,
            "F1@0.25": 2 * P * R / (P + R) if P + R else 0.0,
            "transverse_R@0.25": T[1] / (T[1] + N[1]) if T[1] + N[1] else 0.0,
            "_counts": (int(t), int(fp), int(fn))}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--B", type=int, default=2000); args = ap.parse_args()
    data = {k: collect(*v[:3]) for k, v in MODELS.items()}
    names = sorted(data["final"][0])
    assert names == sorted(data["baseline"][0]) and len(names) == 452, "test sets differ"
    out = {"B": args.B, "seed": 42, "check": {}, "point": {}, "ci95_per_model": {}, "paired_diff_final_minus_baseline": {}}
    for k, (cap, op, direct) in data.items():
        s = stats(cap, op, names)
        saved = json.loads((REPO / "outputs/evaluation" / MODELS[k][3] / "metrics.json").read_text())
        row = [r for r in saved["operating_point"]["rows"] if r["class"] == "all"][0]
        chk = {"mAP50_reaggregated": round(s["mAP50"], 4), "mAP50_metrics_json": saved["overall"]["mAP50"],
               "mAP50_95_reaggregated": round(s["mAP50_95"], 4), "mAP50_95_metrics_json": saved["overall"]["mAP50_95"],
               "this_val_call": {kk: round(vv, 4) for kk, vv in direct.items()},
               "tp_fp_fn_reproduced": s["_counts"], "tp_fp_fn_metrics_json": (row["tp"], row["fp"], row["fn"])}
        chk["exact_match"] = (abs(s["mAP50"] - saved["overall"]["mAP50"]) < 5e-5 and abs(s["mAP50_95"] - saved["overall"]["mAP50_95"]) < 5e-5
                              and s["_counts"] == (row["tp"], row["fp"], row["fn"]))
        out["check"][k] = chk
        out["point"][k] = {kk: round(float(vv), 4) for kk, vv in s.items() if not kk.startswith("_")}
    print(json.dumps(out["check"], indent=1))
    if not all(c["exact_match"] for c in out["check"].values()):
        print("WARNING: point estimates do not reproduce metrics.json exactly - see 'check'")

    groups = defaultdict(list)
    for n in names:
        groups[group_of(n)].append(n)
    glist = list(groups.values())
    out["n_images"], out["n_groups"] = len(names), len(glist)
    keys = [k for k in out["point"]["final"]]
    for unit in ("image", "group"):
        rng = np.random.default_rng(42)
        diffs = {k: [] for k in keys}; per = {m: {k: [] for k in keys} for m in MODELS}
        for _ in range(args.B):
            if unit == "image":
                sel = [names[i] for i in rng.integers(0, len(names), len(names))]
            else:
                sel = [n for i in rng.integers(0, len(glist), len(glist)) for n in glist[i]]
            sb, sf = stats(data["baseline"][0], data["baseline"][1], sel), stats(data["final"][0], data["final"][1], sel)
            for k in keys:
                diffs[k].append(sf[k] - sb[k]); per["baseline"][k].append(sb[k]); per["final"][k].append(sf[k])
        pct = lambda v: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]  # noqa: E731
        out["paired_diff_final_minus_baseline"][unit] = {
            k: {"point": round(out["point"]["final"][k] - out["point"]["baseline"][k], 4), "ci95": pct(v),
                "share_le_0": round(float(np.mean(np.array(v) <= 0)), 4)} for k, v in diffs.items()}
        out["ci95_per_model"][unit] = {m: {k: pct(v) for k, v in per[m].items()} for m in MODELS}
    p = REPO / "outputs/evaluation/audit"; p.mkdir(parents=True, exist_ok=True)
    (p / "bootstrap_exact.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["paired_diff_final_minus_baseline"], indent=1))


if __name__ == "__main__":
    main()
