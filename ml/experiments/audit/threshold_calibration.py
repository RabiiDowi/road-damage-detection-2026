"""Operating-threshold selection on VALIDATION data and confidence calibration of the deployed model.

Protocol (the test split is never used to choose anything):
1. Run the model on val and test with the deployed pre/post-processing (imgsz, NMS IoU from config)
   at conf 0.001 and label every detection TP/FP with evaluate.py's greedy class-aware IoU-0.5 matching.
2. On val, sweep the confidence threshold and pick
     - the F1-optimal global threshold,
     - the F2-optimal global threshold (recall weighted 2x: a screening tool that prefers fewer misses),
     - per-class F1-optimal thresholds.
   Report what each choice gives on test, next to the deployed 0.25.
3. Calibration: is the score a probability that the detection is correct (TP at IoU 0.5)?
   Reliability diagram + expected calibration error (ECE, 10 equal-width bins) for detections with
   score >= 0.25, before and after fitting Platt scaling (logistic on logit(score)) and isotonic
   regression ON VAL; ECE reported on TEST.
Nothing is changed in the deployed configuration.
Usage: python ml/experiments/audit/threshold_calibration.py [--weights ... --imgsz ...]
"""
import argparse, json, sys
from pathlib import Path
import cv2, numpy as np
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "ml"))
from evaluate import match, load_gt  # noqa: E402
from roaddamage.config import load_config  # noqa: E402
from ultralytics import YOLO  # noqa: E402

NAMES = ["longitudinal_crack", "transverse_crack", "alligator_crack", "pothole"]


def run(model, root, split, imgsz, nms_iou):
    conf, cls, tp, n_gt = [], [], [], np.zeros(4, int)
    for f in sorted((root / "images" / split).glob("*.jpg")):
        img = cv2.imread(str(f)); h, w = img.shape[:2]
        r = model.predict(img, conf=0.001, iou=nms_iou, imgsz=imgsz, device="mps", verbose=False, max_det=300)[0]
        n = len(r.boxes)
        pb = r.boxes.xyxy.cpu().numpy() if n else np.zeros((0, 4)); pc = r.boxes.cls.cpu().numpy().astype(int) if n else np.zeros(0, int)
        pf = r.boxes.conf.cpu().numpy() if n else np.zeros(0)
        gb, gc = load_gt(root / "labels" / split / f"{f.stem}.txt", w, h)
        n_gt += np.bincount(gc, minlength=4)
        # Matching must be done per threshold for exactness (greedy matching is conf-ordered, so the TP set
        # at threshold t equals the TP set of matching only boxes >= t). Store per-image data instead.
        conf.append(pf); cls.append(pc); tp.append((pb, pc, pf, gb, gc))
    return {"items": tp, "n_gt": n_gt}


def prf(data, thr):
    """Exact TP/FP/FN per class at a global threshold or per-class thresholds (array of 4)."""
    thr = np.broadcast_to(np.asarray(thr, float), (4,))
    T = np.zeros(4, int); F = np.zeros(4, int)
    for pb, pc, pf, gb, gc in data["items"]:
        k = pf >= thr[pc] if len(pc) else np.zeros(0, bool)
        t, _ = match(pb[k], pc[k], pf[k], gb, gc)
        T += np.bincount(pc[k][t], minlength=4); F += np.bincount(pc[k][~t], minlength=4)
    N = data["n_gt"] - T
    return T, F, N


def summarise(T, F, N):
    t, f, n = T.sum(), F.sum(), N.sum()
    P = t / (t + f) if t + f else 0.0; R = t / (t + n) if t + n else 0.0
    per = {}
    for i, c in enumerate(NAMES):
        p = T[i] / (T[i] + F[i]) if T[i] + F[i] else 0.0; r = T[i] / (T[i] + N[i]) if T[i] + N[i] else 0.0
        per[c] = {"P": round(p, 4), "R": round(r, 4), "F1": round(2 * p * r / (p + r), 4) if p + r else 0.0, "TP": int(T[i]), "FP": int(F[i]), "FN": int(N[i])}
    return {"P": round(P, 4), "R": round(R, 4), "F1": round(2 * P * R / (P + R), 4) if P + R else 0.0,
            "F2": round(5 * P * R / (4 * P + R), 4) if P + R else 0.0, "TP": int(t), "FP": int(f), "FN": int(n), "per_class": per}


def labelled(data):
    """TP labels for all detections at conf>=0.001 (matching on the full set, highest score first)."""
    s, c, y = [], [], []
    for pb, pc, pf, gb, gc in data["items"]:
        t, _ = match(pb, pc, pf, gb, gc)
        s.append(pf); c.append(pc); y.append(t)
    return np.concatenate(s), np.concatenate(c), np.concatenate(y).astype(float)


def ece(p, y, bins=10, lo=0.25):
    edges = np.linspace(lo, 1, bins + 1); e = 0.0; rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (p >= a) & ((p < b) | (b == 1))
        if m.any():
            e += m.sum() / len(p) * abs(p[m].mean() - y[m].mean())
            rows.append({"bin": [round(a, 3), round(b, 3)], "n": int(m.sum()), "mean_score": round(float(p[m].mean()), 4), "precision": round(float(y[m].mean()), 4)})
    return round(float(e), 4), rows


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=cfg["model"]["default_weights"]); ap.add_argument("--imgsz", type=int, default=cfg["inference"]["imgsz"])
    args = ap.parse_args()
    root = REPO / cfg["paths"]["processed_data"]; nms = cfg["inference"]["iou_threshold"]
    model = YOLO(str(REPO / args.weights))
    val, test = run(model, root, "val", args.imgsz, nms), run(model, root, "test", args.imgsz, nms)

    grid = np.round(np.arange(0.05, 0.801, 0.01), 3)
    sweep_val = [(t, summarise(*prf(val, t))) for t in grid]
    t_f1 = float(max(sweep_val, key=lambda x: x[1]["F1"])[0]); t_f2 = float(max(sweep_val, key=lambda x: x[1]["F2"])[0])
    per_cls = []
    for i in range(4):
        best = max(grid, key=lambda t: (lambda T, F, N: (2 * T[i] / (2 * T[i] + F[i] + N[i]) if T[i] else 0.0))(*prf(val, np.where(np.arange(4) == i, t, 1.1))))
        per_cls.append(float(best))
    choices = {"deployed_0.25": 0.25, f"val_F1_opt_{t_f1:.2f}": t_f1, f"val_F2_opt_{t_f2:.2f}": t_f2, "val_per_class_F1_opt": per_cls}
    out = {"weights": args.weights, "imgsz": args.imgsz, "nms_iou": nms, "match_iou": 0.5,
           "selected_on_val": {"F1_opt": t_f1, "F2_opt": t_f2, "per_class_F1_opt": dict(zip(NAMES, per_cls))},
           "val": {k: summarise(*prf(val, v)) for k, v in choices.items()},
           "test": {k: summarise(*prf(test, v)) for k, v in choices.items()}}
    sweep_test = [(t, summarise(*prf(test, t))) for t in grid]

    # calibration
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    sv, _, yv = labelled(val); st, _, yt = labelled(test)
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))  # noqa: E731
    mv, mt = sv >= 0.25, st >= 0.25
    platt = LogisticRegression(C=1e6).fit(lg(sv[mv])[:, None], yv[mv])
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(sv[mv], yv[mv])
    cal = {}
    for name, p in (("raw", st[mt]), ("platt", platt.predict_proba(lg(st[mt])[:, None])[:, 1]), ("isotonic", iso.predict(st[mt]))):
        e, rows = ece(p, yt[mt], lo=0.0 if name != "raw" else 0.25)
        brier = float(np.mean((p - yt[mt]) ** 2))
        cal[name] = {"ECE_test": e, "Brier_test": round(brier, 4), "reliability_test": rows}
    cal["raw"]["ECE_val"] = ece(sv[mv], yv[mv])[0]
    cal["platt_params"] = {"slope": round(float(platt.coef_[0, 0]), 4), "intercept": round(float(platt.intercept_[0]), 4)}
    out["calibration_scores_ge_0.25"] = cal
    outdir = REPO / "outputs/evaluation/audit"; outdir.mkdir(parents=True, exist_ok=True)
    (outdir / f"threshold_calibration_{Path(args.weights).stem}.json").write_text(json.dumps(out, indent=1))

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    for sw, lab in ((sweep_val, "val"), (sweep_test, "test")):
        ax[0].plot([s["R"] for _, s in sw], [s["P"] for _, s in sw], label=lab)
        ax[1].plot(grid, [s["F1"] for _, s in sw], label=f"F1 {lab}"); ax[1].plot(grid, [s["F2"] for _, s in sw], "--", label=f"F2 {lab}")
    for t, mk in ((0.25, "o"), (t_f1, "s"), (t_f2, "^")):
        s = summarise(*prf(test, t)); ax[0].plot(s["R"], s["P"], mk, color="k", label=f"test @ {t:.2f}")
    ax[0].set_xlabel("recall"); ax[0].set_ylabel("precision"); ax[0].set_title("Operating curve (deployed NMS, IoU-0.5 matching)"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
    ax[1].axvline(0.25, color="grey", ls=":"); ax[1].set_xlabel("confidence threshold"); ax[1].set_title("F1 / F2 vs threshold"); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
    for name, mk in (("raw", "o-"), ("platt", "s--"), ("isotonic", "^:")):
        rows = cal[name]["reliability_test"]
        ax[2].plot([r["mean_score"] for r in rows], [r["precision"] for r in rows], mk, label=f"{name} (ECE {cal[name]['ECE_test']})")
    ax[2].plot([0, 1], [0, 1], color="grey", lw=1); ax[2].set_xlabel("score"); ax[2].set_ylabel("fraction correct (TP)")
    ax[2].set_title("Reliability on test (scores >= 0.25; calibrators fit on val)"); ax[2].legend(fontsize=8); ax[2].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(outdir / f"threshold_calibration_{Path(args.weights).stem}.png", dpi=130)
    print(json.dumps({k: {s: {m: v[m] for m in ("P", "R", "F1", "F2", "TP", "FP", "FN")} for s, v in out[k].items()} for k in ("val", "test")}, indent=1))
    print(json.dumps(out["selected_on_val"]), json.dumps({k: (v["ECE_test"], v["Brier_test"]) for k, v in cal.items() if k != "platt_params"}))


if __name__ == "__main__":
    main()
