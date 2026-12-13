"""Final-model calibration, threshold optimisation and pooled per-class evaluation.

Protocol (pre-registered, 11 Dec 2026):
* Model: C1_us640_11s_rfs_s1 (YOLO11s 640), selected on val_b2 only.
* Everything that is FITTED (calibration maps, confidence thresholds) uses val_b2 only.
  Choices between variants are made by 5-fold grouped cross-validation inside val_b2
  (25-frame groups, so near-duplicate frames never straddle folds).
* The held-out test sets test_ci + test_japan + test_us are POOLED: per-class P/R/F1 and
  TP/FP/FN are counted over all pooled detections; AP50 / AP50:95 come from Ultralytics'
  ap_per_class over the pooled raw predictions (conf 0.001, NMS 0.6). Nothing is averaged
  across countries.
* China MotorBike (test_unseen_cm) is reported separately as unseen-domain generalisation and
  never influences any choice.
* Calibration changes only the displayed confidence (monotone map per class). Detection
  performance changes only through the confidence threshold. The two are reported separately.

Inference uses the application's post-processing: imgsz 640, NMS IoU 0.5. Detections are taken
at conf >= 0.01 and labelled once with the greedy confidence-ordered class-aware IoU>=0.5
matching. Because that matching and NMS are both confidence-ordered, raising the threshold only
removes the lowest-scored detections and never changes the label of the ones kept, so
thresholding the stored detections is exact.

Usage: python ml/finalize/finalize_model.py [--device mps]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "ml/kaggle"))
from analyze_session import img_path, lbl_path, list_path, group_of, metrics  # noqa: E402
from eval_lists import NAMES, load_gt, match  # noqa: E402

RUN = "C1_us640_11s_rfs_s1"
SRC = REPO / "outputs/kaggle/rdd-auto/latest-20261211-161427/weights" / f"{RUN}.pt"
SHA = "6aac96cbc31ee8a7c8b81f4093a942e768f0e70ee163b5b8ce99fa8563cc6de2"
OUT = REPO / "outputs/evaluation/final_model"
CACHE = REPO / "outputs/evaluation/kaggle_cache"
POOLED = ["test_ci", "test_japan", "test_us"]
UNSEEN = "test_unseen_cm"
IMGSZ, NMS, FLOOR, DEFAULT_THR = 640, 0.5, 0.01, 0.25
GRID = np.round(np.arange(0.05, 0.901, 0.01), 2)
EPS = 1e-6


def names_of(lst):
    return [ln.strip() for ln in list_path(lst).read_text().splitlines() if ln.strip()]


def predict_list(model, lst, device):
    cf = OUT / "preds" / f"{lst}.pkl"
    if cf.exists():
        return pickle.loads(cf.read_bytes())
    rows = {}
    for n in names_of(lst):
        img = cv2.imread(str(img_path(n))); h, w = img.shape[:2]
        r = model.predict(img, conf=FLOOR, iou=NMS, imgsz=IMGSZ, device=device, max_det=300, verbose=False)[0]
        k = len(r.boxes)
        pb = r.boxes.xyxy.cpu().numpy() if k else np.zeros((0, 4))
        pc = r.boxes.cls.cpu().numpy().astype(int) if k else np.zeros(0, int)
        pf = r.boxes.conf.cpu().numpy() if k else np.zeros(0)
        gb, gc = load_gt(lbl_path(n), w, h)
        tp, _ = match(pb, pc, pf, gb, gc)
        rows[n] = {"pc": pc, "pf": pf, "tp": tp, "ngt": np.bincount(gc, minlength=4)}
    cf.parent.mkdir(parents=True, exist_ok=True); cf.write_bytes(pickle.dumps(rows))
    return rows


def gkey(n):
    g = group_of(n); return f"{g[0]}_{g[1]}"   # stable (no Python hash randomisation)


def flat(rows, names):
    pc = np.concatenate([rows[n]["pc"] for n in names]); pf = np.concatenate([rows[n]["pf"] for n in names])
    tp = np.concatenate([rows[n]["tp"] for n in names])
    grp = np.concatenate([[gkey(n)] * len(rows[n]["pc"]) for n in names]) if names else np.zeros(0, str)
    ngt = np.sum([rows[n]["ngt"] for n in names], axis=0)
    return pc, pf, tp, grp, ngt


# ---------------- calibration ----------------
def logit(s):
    s = np.clip(s, EPS, 1 - EPS); return np.log(s / (1 - s))


def fit_platt(s, y):
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(C=1e6, max_iter=1000).fit(logit(s)[:, None], y.astype(int))
    return {"a": float(m.coef_[0, 0]), "b": float(m.intercept_[0])}


def fit_iso(s, y):
    from sklearn.isotonic import IsotonicRegression
    m = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(s, y.astype(float))
    return {"x": [float(v) for v in m.X_thresholds_], "y": [float(v) for v in m.y_thresholds_]}


def apply_cal(cal, s, c):
    """cal: {"method": ..., "params": {class_name|'all': params}}. Vectorised over detections."""
    out = np.empty(len(s))
    for k in range(4):
        i = c == k
        if not i.any():
            continue
        p = cal["params"].get(NAMES[k], cal["params"].get("all"))
        if cal["method"].endswith("platt"):
            out[i] = 1 / (1 + np.exp(-(p["a"] * logit(s[i]) + p["b"])))
        else:
            out[i] = np.interp(s[i], p["x"], p["y"])
    return out


def fit_cal(method, s, c, y):
    if method == "global_platt":
        return {"method": method, "params": {"all": fit_platt(s, y)}}
    f = fit_platt if method == "per_class_platt" else fit_iso
    return {"method": method, "params": {NAMES[k]: f(s[c == k], y[c == k]) for k in range(4) if (c == k).sum() > 20}}


def ece(p, y, lo=0.0, bins=10):
    edges = np.linspace(lo, 1, bins + 1); e = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        k = (p >= a) & ((p < b) if b < 1 else (p <= b))
        if k.any():
            e += k.mean() * abs(p[k].mean() - y[k].mean())
    return float(e)


def folds(grp, k=5, seed=0):
    u = np.unique(grp); rng = np.random.default_rng(seed); rng.shuffle(u)
    fid = {g: i % k for i, g in enumerate(u)}
    return np.array([fid[g] for g in grp])


# ---------------- thresholds ----------------
def counts(pc, pf, tp, ngt, thr):
    """thr: array of 4 per-class thresholds. Returns tp, fp, fn per class."""
    t = np.zeros(4, int); f = np.zeros(4, int)
    keep = pf >= thr[pc]
    for k in range(4):
        i = keep & (pc == k); t[k] = int(tp[i].sum()); f[k] = int((~tp[i]).sum())
    return t, f, ngt - t


def f1(t, f, m):
    P = t / (t + f) if t + f else 0.0; R = t / (t + m) if t + m else 0.0
    return 2 * P * R / (P + R) if P + R else 0.0


def best_thresholds(pc, pf, tp, ngt, mode):
    if mode == "global":
        sc = [f1(*[x.sum() for x in counts(pc, pf, tp, ngt, np.full(4, g))]) for g in GRID]
        return np.full(4, GRID[int(np.argmax(sc))])
    thr = np.zeros(4)
    for k in range(4):
        i = pc == k
        sc = []
        for g in GRID:
            keep = pf[i] >= g; t = int(tp[i][keep].sum()); f = int((~tp[i][keep]).sum()); sc.append(f1(t, f, ngt[k] - t))
        thr[k] = GRID[int(np.argmax(sc))]
    return thr


# ---------------- tables ----------------
def table(rows, names, cap_ap, thr, cal):
    pc, pf, tp, _, ngt = flat(rows, names)
    keep = pf >= thr[pc]
    pc, pf, tp = pc[keep], pf[keep], tp[keep]
    pcal = apply_cal(cal, pf, pc) if len(pf) else pf
    out = {}
    for k in [0, 1, 2, 3, None]:
        i = np.ones(len(pc), bool) if k is None else pc == k
        t = int(tp[i].sum()); f = int((~tp[i]).sum()); n = int(ngt.sum() if k is None else ngt[k]); m = n - t
        P = t / (t + f) if t + f else 0.0; R = t / n if n else 0.0
        key = "overall" if k is None else NAMES[k]
        ap = cap_ap if k is None else cap_ap[NAMES[k]]
        out[key] = {
            "threshold": None if k is None else float(thr[k]),
            "n_gt": n, "tp": t, "fp": f, "fn": m, "P": P, "R": R, "F1": 2 * P * R / (P + R) if P + R else 0.0,
            "AP50": ap["AP50"] if k is not None else ap["mAP50"], "AP50_95": ap["AP50_95"] if k is not None else ap["mAP50_95"],
            "raw_mean": float(pf[i].mean()) if i.any() else None, "raw_median": float(np.median(pf[i])) if i.any() else None,
            "cal_mean": float(pcal[i].mean()) if i.any() else None, "cal_median": float(np.median(pcal[i])) if i.any() else None,
            "cal_mean_tp": float(pcal[i & tp].mean()) if (i & tp).any() else None,
            "raw_mean_tp": float(pf[i & tp].mean()) if (i & tp).any() else None,
            "ECE_raw": ece(pf[i], tp[i]) if i.any() else None, "ECE_cal": ece(pcal[i], tp[i]) if i.any() else None,
            "brier_raw": float(np.mean((pf[i] - tp[i]) ** 2)) if i.any() else None,
            "brier_cal": float(np.mean((pcal[i] - tp[i]) ** 2)) if i.any() else None}
    return out


def boot_ci(rows, names, thr, B=1000, seed=0):
    """Group bootstrap (25-frame groups) of pooled per-class/overall P, R, F1 at the given thresholds."""
    groups = {}
    for n in names:
        groups.setdefault(group_of(n), []).append(n)
    keys = list(groups); rng = np.random.default_rng(seed)
    per = {}
    for n in names:   # precompute per-image counts
        r = rows[n]; keep = r["pf"] >= thr[r["pc"]]
        t = np.bincount(r["pc"][keep & r["tp"]], minlength=4); f = np.bincount(r["pc"][keep & ~r["tp"]], minlength=4)
        per[n] = (t, f, r["ngt"])
    gsum = {g: tuple(np.sum([per[n][j] for n in groups[g]], axis=0) for j in range(3)) for g in keys}
    G = np.array([np.concatenate(gsum[g]) for g in keys])  # (ngroups, 12)
    res = {k: {"P": [], "R": [], "F1": []} for k in NAMES + ["overall"]}
    for _ in range(B):
        s = G[rng.integers(0, len(keys), len(keys))].sum(0); t, f, n = s[:4], s[4:8], s[8:]
        for k, (tt, ff, nn) in enumerate(zip(t, f, n)):
            P = tt / (tt + ff) if tt + ff else 0.0; R = tt / nn if nn else 0.0
            res[NAMES[k]]["P"].append(P); res[NAMES[k]]["R"].append(R); res[NAMES[k]]["F1"].append(2 * P * R / (P + R) if P + R else 0.0)
        tt, ff, nn = t.sum(), f.sum(), n.sum(); P = tt / (tt + ff); R = tt / nn
        res["overall"]["P"].append(P); res["overall"]["R"].append(R); res["overall"]["F1"].append(2 * P * R / (P + R))
    return {k: {m: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)] for m, v in d.items()} for k, d in res.items()}


def pooled_ap(lists):
    cap, op = {}, {}
    for t in lists:
        f = next(CACHE.glob(f"{RUN}__{t}__*.pkl"))
        c, o, _ = pickle.loads(f.read_bytes()); cap.update(c); op.update(o)
    return metrics(cap, op, list(cap))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="mps"); a = ap.parse_args()
    assert hashlib.sha256(SRC.read_bytes()).hexdigest() == SHA, "weights changed"
    OUT.mkdir(parents=True, exist_ok=True)
    from ultralytics import YOLO
    model = YOLO(str(SRC))
    rows = {}
    for lst in ["val_b2", *POOLED, UNSEEN]:
        rows[lst] = predict_list(model, lst, a.device); print("predicted", lst, len(rows[lst]), flush=True)

    # ---- fit on val_b2 ----
    vn = list(rows["val_b2"]); vpc, vpf, vtp, vgrp, vngt = flat(rows["val_b2"], vn)
    fold = folds(vgrp)
    sel = {"calibration_cv": {}, "threshold_cv": {}}
    m_fit = vpf >= 0.05   # calibration is fitted on the range the app can show (thresholds >= 0.05)
    for method in ["global_platt", "per_class_platt", "per_class_isotonic"]:
        pr = np.empty(m_fit.sum()); s, c, y, fo = vpf[m_fit], vpc[m_fit], vtp[m_fit], fold[m_fit]
        for k in range(5):
            cal = fit_cal(method, s[fo != k], c[fo != k], y[fo != k]); pr[fo == k] = apply_cal(cal, s[fo == k], c[fo == k])
        sel["calibration_cv"][method] = {"brier": float(np.mean((pr - y) ** 2)), "ece": ece(pr, y)}
    sel["calibration_cv"]["raw"] = {"brier": float(np.mean((vpf[m_fit] - vtp[m_fit]) ** 2)), "ece": ece(vpf[m_fit], vtp[m_fit])}
    method = min(["global_platt", "per_class_platt", "per_class_isotonic"], key=lambda m: sel["calibration_cv"][m]["brier"])
    cal = fit_cal(method, vpf[m_fit], vpc[m_fit], vtp[m_fit])

    # thresholds: global vs per-class F1-optimal, chosen by grouped CV F1 (pooled out-of-fold counts)
    vimg = {n: i for i, n in enumerate(vn)}
    imgf = folds(np.array([gkey(x) for x in vn])); img_fold = {n: imgf[i] for n, i in vimg.items()}
    for mode in ["global", "per_class"]:
        T = np.zeros(4, int); F = np.zeros(4, int); M = np.zeros(4, int)
        for k in range(5):
            tr = [n for n in vn if img_fold[n] != k]; te = [n for n in vn if img_fold[n] == k]
            thr = best_thresholds(*[flat(rows["val_b2"], tr)[j] for j in (0, 1, 2)], flat(rows["val_b2"], tr)[4], mode)
            t, f, m = counts(*[flat(rows["val_b2"], te)[j] for j in (0, 1, 2)], flat(rows["val_b2"], te)[4], thr)
            T += t; F += f; M += m
        sel["threshold_cv"][mode] = {"F1_overall": f1(T.sum(), F.sum(), M.sum()),
                                     "F1_per_class": [round(f1(T[k], F[k], M[k]), 4) for k in range(4)]}
    t, f, m = counts(vpc, vpf, vtp, vngt, np.full(4, DEFAULT_THR))
    sel["threshold_cv"]["default_0.25"] = {"F1_overall": f1(t.sum(), f.sum(), m.sum())}
    # the untuned default competes on equal terms: tuning is adopted only if it wins out-of-fold
    mode = max(["default_0.25", "global", "per_class"], key=lambda md: sel["threshold_cv"][md]["F1_overall"])
    tuned_mode = max(["global", "per_class"], key=lambda md: sel["threshold_cv"][md]["F1_overall"])
    tuned = best_thresholds(vpc, vpf, vtp, vngt, tuned_mode)
    thr = np.full(4, DEFAULT_THR) if mode == "default_0.25" else tuned
    # supplementary operating point: lowest per-class threshold reaching precision >= 0.70 on val
    # (shows the precision/recall trade-off; NOT deployed, thresholds are not raised to hide errors)
    p70 = np.zeros(4)
    for k in range(4):
        i = vpc == k; ok = [g for g in GRID if (vpf[i] >= g).any() and vtp[i][vpf[i] >= g].mean() >= 0.70]
        p70[k] = min(ok) if ok else GRID[-1]
    sel["tuned_candidate"] = {"mode": tuned_mode, "thresholds": dict(zip(NAMES, map(float, tuned)))}
    sel["precision70_supplementary"] = dict(zip(NAMES, map(float, p70)))
    sel["chosen"] = {"calibration": method, "threshold_mode": mode, "thresholds": dict(zip(NAMES, map(float, thr)))}
    print(json.dumps(sel, indent=1), flush=True)

    # ---- evaluate (test sets never used above) ----
    res = {"protocol": __doc__, "model": RUN, "weights_sha256": SHA, "selection": sel, "calibration": cal}
    for name, lists in [("pooled_CI_Japan_US", POOLED), ("unseen_China_MotorBike", [UNSEEN]), ("val_b2", ["val_b2"])]:
        merged = {}
        for l in lists:
            merged.update(rows[l])
        names = list(merged); apm = pooled_ap(lists)
        res[name] = {"n_images": len(names),
                     "before_default_0.25": table(merged, names, apm, np.full(4, DEFAULT_THR), cal),
                     "after_optimised_candidate": table(merged, names, apm, tuned, cal),
                     "final_operating_point": table(merged, names, apm, thr, cal),
                     "supplementary_precision70": table(merged, names, apm, p70, cal)}
        if name != "val_b2":
            res[name]["ci_before"] = boot_ci(merged, names, np.full(4, DEFAULT_THR))
            res[name]["ci_after_candidate"] = boot_ci(merged, names, tuned)
            res[name]["ci_precision70"] = boot_ci(merged, names, p70)
    # per-country breakdown at the final operating point (reference only)
    res["per_country_after"] = {l: table(rows[l], list(rows[l]), pooled_ap([l]), thr, cal)["overall"] for l in POOLED + [UNSEEN]}
    res["max_detections_per_image_at_final_thr"] = int(max(int((r["pf"] >= thr[r["pc"]]).sum()) for l in rows for r in rows[l].values()))
    (OUT / "final_evaluation.json").write_text(json.dumps(res, indent=1, default=float))
    (OUT / "calibration.json").write_text(json.dumps({"model": "models/yolo11s_rdd_expanded640.pt", "weights_sha256": SHA,
                                                       "fitted_on": "val_b2 (CI+Japan+US validation, 2,544 images)",
                                                       "thresholds": sel["chosen"]["thresholds"], **cal}, indent=1))
    print("wrote", OUT / "final_evaluation.json")


if __name__ == "__main__":
    main()
