"""Per-country test metrics (Czech vs India) for baseline and final, with the exact headline conventions
(Ultralytics match arrays for mAP; evaluate.py operating point at 0.25) and a 25-frame-group bootstrap CI.
This is still a within-country held-out test, NOT a cross-country generalisation test.
Usage: python ml/experiments/audit/per_country.py"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bootstrap_exact import MODELS, REPO, collect, group_of, stats  # noqa: E402

data = {k: collect(*v[:3]) for k, v in MODELS.items()}
names = sorted(data["final"][0]); out = {}
for country in ("Czech", "India"):
    sel = [n for n in names if n.startswith(country)]
    groups = defaultdict(list)
    for n in sel: groups[group_of(n)].append(n)
    gl = list(groups.values()); rng = np.random.default_rng(42); res = {"images": len(sel), "groups": len(gl),
          "gt_boxes": int(sum(len(data["final"][0][n]["target_cls"]) for n in sel))}
    for m in MODELS:
        s = stats(*data[m][:2], sel); res[m] = {k: round(float(v), 4) for k, v in s.items() if not k.startswith("_")}
        res[m]["tp_fp_fn@0.25"] = s["_counts"]
    d = []
    for _ in range(1000):
        b = [n for i in rng.integers(0, len(gl), len(gl)) for n in gl[i]]
        d.append({k: stats(*data["final"][:2], b)[k] - stats(*data["baseline"][:2], b)[k] for k in ("mAP50", "R@0.25")})
    res["diff_final_minus_baseline_group_ci95"] = {k: [round(float(np.percentile([x[k] for x in d], q)), 4) for q in (2.5, 97.5)] for k in ("mAP50", "R@0.25")}
    out[country] = res; print(country, json.dumps(res))
(REPO / "outputs/evaluation/audit/per_country.json").write_text(json.dumps(out, indent=1))
