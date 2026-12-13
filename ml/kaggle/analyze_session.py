"""Analyse a fetched Kaggle session: per-class metrics, confidence distributions and paired
group-bootstrap CIs on both fixed test sets (Czech+India `test_ci`, Japan `test_japan`).

* Headline numbers = the CUDA evaluation made on Kaggle at the end of each run (results/<run>.json).
* For confidence distributions and CIs every model is re-run locally (MPS) with the exact Ultralytics
  validator conventions (conf 0.001, NMS IoU 0.6) + the operating point (conf 0.25, NMS IoU 0.5,
  greedy IoU>=0.5 matching). The local point estimates are reported next to the CUDA ones.
* Bootstrap: paired, resampling 25-frame groups (country, frame // 25), B = 2000.
* Reference models: the local baseline and the deployed model (read-only).

Usage: python ml/kaggle/analyze_session.py --fetched outputs/kaggle/rdd-auto/<dir> --out outputs/evaluation/kaggle_session1
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_lists import NAMES, load_gt, match  # noqa: E402

PACK = REPO / "data/processed/kaggle_pack"
POOL = PACK / "pool"
XP = REPO / "data/processed/kaggle_expansion"           # US + China MotorBike (optional)
TESTS = ["test_ci", "test_japan"]


def img_path(n):
    p = POOL / "images" / n
    return p if p.exists() else XP / "images" / n


def lbl_path(n):
    p = POOL / "labels" / f"{Path(n).stem}.txt"
    return p if p.exists() else XP / "labels" / f"{Path(n).stem}.txt"


def list_path(t):
    p = PACK / "lists" / f"{t}.txt"
    return p if p.exists() else XP / "upload/lists" / f"{t}.txt"
REFS = {"local_baseline": ("models/yolo11n_rdd.pt", 512), "local_deployed": ("models/yolo11n_rdd_full640.pt", 640)}
COMPARISONS = [  # (a, b, question) -> reported as b - a
    ("A0_baseline512_s0", "A4_full640_rfs_s0", "full640 package vs baseline (cloud reproduction)"),
    ("A0_baseline512_s0", "A1_baseline512_e60_s0", "schedule: 60 vs 25 epochs"),
    ("A5_full640_norfs_s0", "A4_full640_rfs_s0", "repeat-factor sampling"),
    ("A4_full640_rfs_s0", "B1_japan640_rfs_s0", "adding Japanese training data"),
    ("local_deployed", "B1_japan640_rfs_s0", "B1 vs currently deployed model"),
    ("A6_ci640_b1cfg_s0", "B1_japan640_rfs_s0", "Japanese data, matched recipe (B1 vs control)"),
    ("B1u_japan640_norfs_s0", "B1_japan640_rfs_s0", "RFS with the larger dataset"),
    # Session 3: B1 seed 1 is the MEDIAN B1 seed on test_ci (s0 was the luckiest), so it is the fair reference
    ("B1_japan640_rfs_s1", "B2_us640_rfs_s0", "adding US training data (B2 vs median B1 seed)"),
    ("B2_us640_rfs_s0", "C1_us640_11s_rfs_s0", "capacity: YOLO11s vs YOLO11n on the same data"),
    ("B1_japan640_rfs_s1", "C1_us640_11s_rfs_s0", "C1 vs median B1 seed"),
    ("local_deployed", "B2_us640_rfs_s0", "B2 vs currently deployed model"),
    ("local_deployed", "C1_us640_11s_rfs_s0", "C1 vs currently deployed model"),
    # Session 4
    ("C1_us640_11s_rfs_s0", "C1_us640_11s_rfs_s1", "C1 seed agreement (s1 vs s0)"),
    ("B2_us640_rfs_s0", "B3_us768_rfs_s0", "resolution: 768 vs 640 px (YOLO11n)"),
    ("B3_us768_rfs_s0", "C1_us640_11s_rfs_s1", "final candidate C1 s1 vs B3 768"),
    ("local_deployed", "C1_us640_11s_rfs_s1", "C1 s1 vs currently deployed model"),
]


def group_of(name):
    stem = Path(name).stem
    return stem.split("_")[0], int("".join(c for c in stem if c.isdigit())) // 25


def collect(weights, imgsz, names, device):
    from ultralytics import YOLO
    from ultralytics.utils import metrics as um
    cap, orig = {}, um.DetMetrics.update_stats

    def hook(self, stat):
        cap[Path(stat["im_name"]).name] = {k: np.array(stat[k]).copy() for k in ("tp", "conf", "pred_cls", "target_cls")}
        return orig(self, stat)
    tmp = Path(tempfile.mkdtemp())
    lst = tmp / "l.txt"; lst.write_text("\n".join(str(img_path(n)) for n in names) + "\n")
    (tmp / "d.yaml").write_text(yaml.safe_dump({"path": str(tmp), "train": str(lst), "val": str(lst), "names": dict(enumerate(NAMES))}))
    model = YOLO(str(weights))
    um.DetMetrics.update_stats = hook
    try:
        v = model.val(data=str(tmp / "d.yaml"), split="val", imgsz=imgsz, batch=8, conf=0.001, iou=0.6, device=device,
                      plots=False, verbose=False, project=str(tmp), name="v", exist_ok=True)
    finally:
        um.DetMetrics.update_stats = orig
    op = {}
    for n in names:
        img = cv2.imread(str(img_path(n))); h, w = img.shape[:2]
        r = model.predict(img, conf=0.25, iou=0.5, imgsz=imgsz, device=device, verbose=False)[0]
        k = len(r.boxes)
        pb = r.boxes.xyxy.cpu().numpy() if k else np.zeros((0, 4))
        pc = r.boxes.cls.cpu().numpy().astype(int) if k else np.zeros(0, int)
        pf = r.boxes.conf.cpu().numpy() if k else np.zeros(0)
        gb, gc = load_gt(lbl_path(n), w, h)
        tp, used = match(pb, pc, pf, gb, gc)
        op[n] = {"pc": pc, "pf": pf, "tp": tp, "fn": np.bincount(gc[~used], minlength=4)}
    return cap, op, {"mAP50": float(v.box.map50), "mAP50_95": float(v.box.map)}


def metrics(cap, op, names):
    from ultralytics.utils.metrics import ap_per_class
    tp = np.concatenate([cap[n]["tp"] for n in names]); conf = np.concatenate([cap[n]["conf"] for n in names])
    pc = np.concatenate([cap[n]["pred_cls"] for n in names]); gt = np.concatenate([cap[n]["target_cls"] for n in names])
    res = ap_per_class(tp, conf, pc, gt); ap, cls = res[5], res[6].astype(int)
    out = {"mAP50": float(ap[:, 0].mean()), "mAP50_95": float(ap.mean())}
    for c in range(4):
        i = np.flatnonzero(cls == c)
        t = sum(int((op[n]["tp"] & (op[n]["pc"] == c)).sum()) for n in names)
        f = sum(int((~op[n]["tp"] & (op[n]["pc"] == c)).sum()) for n in names)
        m = sum(int(op[n]["fn"][c]) for n in names)
        P = t / (t + f) if t + f else 0.0; R = t / (t + m) if t + m else 0.0
        out[NAMES[c]] = {"AP50": float(ap[i[0], 0]) if len(i) else float("nan"),
                         "AP50_95": float(ap[i[0]].mean()) if len(i) else float("nan"),
                         "P": P, "R": R, "F1": 2 * P * R / (P + R) if P + R else 0.0, "tp": t, "fp": f, "fn": m}
    T = sum(out[c]["tp"] for c in NAMES); F = sum(out[c]["fp"] for c in NAMES); M = sum(out[c]["fn"] for c in NAMES)
    P = T / (T + F) if T + F else 0.0; R = T / (T + M) if T + M else 0.0
    out.update({"P": P, "R": R, "F1": 2 * P * R / (P + R) if P + R else 0.0, "tp": T, "fp": F, "fn": M})
    return out


THRS = (0.5, 0.6, 0.7, 0.8)
EBINS = np.linspace(0.25, 1.0, 11)   # same convention as the audit: 10 bins over scores >= 0.25


def ece_rel(scores, correct):
    rel, e = [], 0.0
    for lo, hi in zip(EBINS[:-1], EBINS[1:]):
        k = (scores >= lo) & ((scores < hi) if hi < 1 else (scores <= hi))
        if k.any():
            rel.append({"lo": round(float(lo), 3), "hi": round(float(hi), 3), "n": int(k.sum()),
                        "mean_conf": round(float(scores[k].mean()), 4), "precision": round(float(correct[k].mean()), 4)})
            e += k.mean() * abs(scores[k].mean() - correct[k].mean())
    return round(float(e), 4), rel


def conf_dist(op, names):
    d = {}
    for c in [None, 0, 1, 2, 3]:
        sc, ok = [], []
        for n in names:
            o = op[n]; k = np.ones(len(o["pc"]), bool) if c is None else (o["pc"] == c)
            sc += list(o["pf"][k]); ok += list(o["tp"][k])
        sc, ok = np.array(sc, float), np.array(ok, bool)
        tps, fps = sc[ok], sc[~ok]
        q = lambda a: [round(float(x), 3) for x in np.quantile(a, [0.1, 0.25, 0.5, 0.75, 0.9])] if len(a) else []  # noqa: E731
        bins = np.linspace(0.25, 1.0, 16)
        e, rel = ece_rel(sc, ok) if len(sc) else (None, [])
        d["all" if c is None else NAMES[c]] = {
            "n_tp": int(len(tps)), "n_fp": int(len(fps)),
            "tp_mean": round(float(tps.mean()), 4) if len(tps) else None, "tp_median": round(float(np.median(tps)), 4) if len(tps) else None,
            "fp_mean": round(float(fps.mean()), 4) if len(fps) else None, "fp_median": round(float(np.median(fps)), 4) if len(fps) else None,
            "tp_quantiles_10_25_50_75_90": q(tps), "fp_quantiles_10_25_50_75_90": q(fps),
            "pct_of_tp_at_or_above": {str(t): round(float((tps >= t).mean() * 100), 1) if len(tps) else None for t in THRS},
            "precision_at_or_above": {str(t): (round(float(ok[sc >= t].mean()), 4) if (sc >= t).any() else None) for t in THRS},
            "n_detections_at_or_above": {str(t): int((sc >= t).sum()) for t in THRS},
            "ece_10bin_ge025": e, "reliability": rel,
            "hist_bins": [round(float(b), 2) for b in bins],
            "tp_hist": np.histogram(tps, bins)[0].tolist(), "fp_hist": np.histogram(fps, bins)[0].tolist()}
    return d


def reliability_plot(report, models, path):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(TESTS), figsize=(6 * len(TESTS), 5))
    for ax, t in zip(np.atleast_1d(axes), TESTS):
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
        for m in models:
            c = report["conf"].get(m, {}).get(t, {}).get("all")
            if c and c["reliability"]:
                r = c["reliability"]
                ax.plot([b["mean_conf"] for b in r], [b["precision"] for b in r], "o-", label=f"{m} (ECE {c['ece_10bin_ge025']:.3f})")
        ax.set(xlim=(0.2, 1), ylim=(0, 1), xlabel="raw confidence (bin mean)", ylabel="fraction correct (IoU>=0.5)", title=t)
        ax.legend(fontsize=7); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def seed_stats(runs):
    """Mean / SD over seeds (CUDA headline numbers) - training variability, separate from bootstrap CIs."""
    groups = {}
    for name, v in runs.items():
        if v["result"]["status"] != "complete":
            continue
        groups.setdefault(name.rsplit("_s", 1)[0], []).append(v["result"]["test"])
    out = {}
    for exp, tests in groups.items():
        out[exp] = {"n_seeds": len(tests)}
        for t in TESTS:
            if not all(t in x for x in tests):
                continue
            vals = {"mAP50": [x[t]["overall"]["mAP50"] for x in tests], "mAP50_95": [x[t]["overall"]["mAP50_95"] for x in tests],
                    "P@.25": [x[t]["operating_point"]["all"]["precision"] for x in tests],
                    "R@.25": [x[t]["operating_point"]["all"]["recall"] for x in tests],
                    "F1@.25": [x[t]["operating_point"]["all"]["f1"] for x in tests],
                    "transverse_AP50": [x[t]["per_class"].get("transverse_crack", {}).get("mAP50", np.nan) for x in tests]}
            out[exp][t] = {k: {"mean": round(float(np.mean(v)), 4), "sd": round(float(np.std(v, ddof=1)), 4) if len(v) > 1 else None,
                               "values": [round(float(x), 4) for x in v]} for k, v in vals.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetched", type=Path, nargs="+", required=True); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--B", type=int, default=2000); ap.add_argument("--device", default="mps")
    ap.add_argument("--tests", nargs="+", default=None, help="test lists (default test_ci test_japan)")
    ap.add_argument("--compare-only", nargs="*", default=None, help="keep comparisons whose 'b' model name contains one of these")
    a = ap.parse_args()
    global TESTS
    if a.tests:
        TESTS = a.tests
    a.out.mkdir(parents=True, exist_ok=True)
    runs = {}
    for fd in a.fetched:
      for f in sorted(fd.glob("**/results/*_s*.json")):
        r = json.loads(f.read_text())
        w = next(iter(fd.glob(f"**/weights/{r['run']}.pt")), None)
        runs[r["run"]] = {"result": r, "weights": w, "imgsz": r["recipe"]["imgsz"]}
    models = {k: {"weights": v["weights"], "imgsz": v["imgsz"]} for k, v in runs.items() if v["result"]["status"] == "complete" and v["weights"]}
    models.update({k: {"weights": REPO / w, "imgsz": s} for k, (w, s) in REFS.items()})
    lists = {t: [ln.strip() for ln in list_path(t).read_text().splitlines() if ln.strip()] for t in TESTS}
    data, report = {}, {"runs": {k: {x: v["result"].get(x) for x in ("status", "message", "train_time_h", "epochs_completed",
                                                                     "best_epoch_by_fitness", "sessions", "recipe")}
                                 for k, v in runs.items()},
                        "cuda_test": {k: v["result"].get("test") for k, v in runs.items()}, "local": {}, "conf": {}, "bootstrap": {}}
    for m, spec in models.items():
        for t in TESTS:
            import hashlib, pickle
            key = hashlib.sha256(Path(spec["weights"]).read_bytes()).hexdigest()[:16]
            cf = REPO / "outputs/evaluation/kaggle_cache" / f"{m}__{t}__{key}.pkl"
            if cf.exists():
                cap, op, direct = pickle.loads(cf.read_bytes())
            else:
                cap, op, direct = collect(spec["weights"], spec["imgsz"], lists[t], a.device)
                cf.parent.mkdir(parents=True, exist_ok=True); cf.write_bytes(pickle.dumps((cap, op, direct)))
            data[(m, t)] = (cap, op)
            report["local"].setdefault(m, {})[t] = {**metrics(cap, op, lists[t]), "validator_direct": direct}
            report["conf"].setdefault(m, {})[t] = conf_dist(op, lists[t])
            print(m, t, {k: round(report["local"][m][t][k], 4) for k in ("mAP50", "mAP50_95", "P", "R", "F1")}, flush=True)
    rng = np.random.default_rng(0)
    for t in TESTS:
        names = lists[t]; groups = {}
        for n in names:
            groups.setdefault(group_of(n), []).append(n)
        keys = list(groups)
        samples = [[n for g in rng.choice(len(keys), len(keys)) for n in groups[keys[g]]] for _ in range(a.B)]
        for x, y, q in COMPARISONS:
            if a.compare_only is not None and not any(c in y for c in a.compare_only):
                continue
            if (x, t) not in data or (y, t) not in data:
                continue
            fields = ("mAP50", "mAP50_95", "F1", "R", "P")
            pt = {k: report["local"][y][t][k] - report["local"][x][t][k] for k in fields}
            pt["transverse_AP50"] = report["local"][y][t]["transverse_crack"]["AP50"] - report["local"][x][t]["transverse_crack"]["AP50"]
            boots = {k: [] for k in pt}
            for s in samples:
                mx, my = metrics(*data[(x, t)], s), metrics(*data[(y, t)], s)
                for k in fields:
                    boots[k].append(my[k] - mx[k])
                boots["transverse_AP50"].append(my["transverse_crack"]["AP50"] - mx["transverse_crack"]["AP50"])
            report["bootstrap"].setdefault(t, {})[f"{y} - {x}"] = {
                "question": q, "groups": len(keys),
                **{k: {"delta": round(pt[k], 4), "ci95": [round(float(np.nanpercentile(boots[k], p)), 4) for p in (2.5, 97.5)]} for k in pt}}
            print(t, y, "-", x, {k: (round(pt[k], 3), report["bootstrap"][t][f"{y} - {x}"][k]["ci95"]) for k in ("mAP50", "F1", "transverse_AP50")}, flush=True)
    report["seed_stats"] = seed_stats(runs)
    reliability_plot(report, [m for m in ("local_deployed", "A4_full640_rfs_s0", "A6_ci640_b1cfg_s0", "B1_japan640_rfs_s0",
                                          "B1u_japan640_norfs_s0", "B2_us640_rfs_s0", "C1_us640_11s_rfs_s0") if m in models], a.out / "reliability.png")
    (a.out / "session_analysis.json").write_text(json.dumps(report, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print("wrote", a.out / "session_analysis.json")


if __name__ == "__main__":
    main()
