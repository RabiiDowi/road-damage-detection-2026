"""Reliability diagrams (raw vs calibrated confidence) of the final model at the deployed operating point.

Reads the cached predictions written by finalize_model.py. Writes reliability.json (used by the app's
performance page) and reliability_final.png (report figure).
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "ml/finalize")); sys.path.insert(0, str(REPO / "ml/kaggle"))
from finalize_model import OUT, POOLED, UNSEEN, apply_cal, flat  # noqa: E402

cal = json.loads((OUT / "calibration.json").read_text())
thr = np.array([cal["thresholds"][k] for k in ["longitudinal_crack", "transverse_crack", "alligator_crack", "pothole"]])
EDGES = np.linspace(0, 1, 11)


def bins(p, y):
    out = []
    for a, b in zip(EDGES[:-1], EDGES[1:]):
        k = (p >= a) & ((p < b) if b < 1 else (p <= b))
        if k.sum() >= 10:
            out.append({"lo": round(float(a), 2), "hi": round(float(b), 2), "n": int(k.sum()),
                        "mean_conf": round(float(p[k].mean()), 4), "precision": round(float(y[k].mean()), 4)})
    return out


res = {}
for name, lists in [("pooled_CI_Japan_US", POOLED), ("unseen_China_MotorBike", [UNSEEN])]:
    rows = {}
    for l in lists:
        rows.update(pickle.loads((OUT / "preds" / f"{l}.pkl").read_bytes()))
    pc, pf, tp, _, _ = flat(rows, list(rows))
    k = pf >= thr[pc]; pc, pf, tp = pc[k], pf[k], tp[k]
    res[name] = {"raw": bins(pf, tp), "calibrated": bins(apply_cal(cal, pf, pc), tp)}
(OUT / "reliability.json").write_text(json.dumps(res, indent=1))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
for ax, (name, title) in zip(axes, [("pooled_CI_Japan_US", "Pooled CI+Japan+US test"), ("unseen_China_MotorBike", "China MotorBike (unseen)")]):
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
    for key, col in [("raw", "#94a3b8"), ("calibrated", "#2563eb")]:
        b = res[name][key]
        ax.plot([x["mean_conf"] for x in b], [x["precision"] for x in b], "o-", color=col, label=f"{key} confidence")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="confidence (bin mean)", ylabel="fraction correct (IoU ≥ 0.5)", title=title)
    ax.grid(alpha=.3); ax.legend()
fig.tight_layout(); fig.savefig(OUT / "reliability_final.png", dpi=150)
print(json.dumps({k: {m: len(v) for m, v in d.items()} for k, d in res.items()}))
