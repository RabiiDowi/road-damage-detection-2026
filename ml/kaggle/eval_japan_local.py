"""Cross-country baseline: evaluate the existing (Czech+India-trained) models on the Japan hold-out.
Inference only, local (MPS). Japan was never used for training or model selection of these models.
Also re-evaluates test_ci through the same code path as a consistency check.
Output: outputs/evaluation/japan_crosscountry/{results.json, summary.md}
Usage: python ml/kaggle/eval_japan_local.py
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_lists import evaluate  # noqa: E402

PACK = REPO / "data/processed/kaggle_pack"
OUT = REPO / "outputs/evaluation/japan_crosscountry"
MODELS = {"baseline (yolo11n_rdd, 512)": ("models/yolo11n_rdd.pt", 512),
          "deployed (yolo11n_rdd_full640, 640)": ("models/yolo11n_rdd_full640.pt", 640)}


def main():
    import torch
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    for label, (w, imgsz) in MODELS.items():
        res[label] = {t: evaluate(str(REPO / w), PACK / "pool", PACK / "lists" / f"{t}.txt", imgsz, dev, OUT / "work")
                      for t in ("test_ci", "test_japan", "val_japan")}
    import shutil
    shutil.rmtree(OUT / "work", ignore_errors=True)
    (OUT / "results.json").write_text(json.dumps(res, indent=1))
    lines = ["| Model | Set | Images | mAP50 | mAP50-95 | P@.25 | R@.25 | F1@.25 | AP50 long. | AP50 transv. | AP50 allig. | AP50 pothole |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for label, r in res.items():
        for t, v in r.items():
            pc = [v["per_class"].get(c, {}).get("mAP50", float("nan")) for c in
                  ("longitudinal_crack", "transverse_crack", "alligator_crack", "pothole")]
            op = v["operating_point"]["all"]
            lines.append(f"| {label} | {t} | {v['n_images']} | {v['overall']['mAP50']:.3f} | {v['overall']['mAP50_95']:.3f} | "
                         f"{op['precision']:.3f} | {op['recall']:.3f} | {op['f1']:.3f} | " + " | ".join(f"{x:.3f}" for x in pc) + " |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
