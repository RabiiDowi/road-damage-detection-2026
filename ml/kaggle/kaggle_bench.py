"""Short GPU benchmark: 1 training epoch per configuration, measuring train throughput, validation
time and peak GPU memory. Results are measurements, used to plan the real schedule.

Usage (notebook runs it):
  python kaggle_bench.py --pack P --pool POOL --work W --configs n512_b16,n640_b8 --device 0 --tag single
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from kaggle_train import data_yaml, env_info  # noqa: E402

# name: (weights, train list, imgsz, batch, cache)
CONFIGS = {
    "n512_b16": ("yolo11n.pt", "baseline_train", 512, 16, False),     # A0/A1 recipe
    "n640_b8": ("yolo11n.pt", "full_train_rfs", 640, 8, False),       # A4/A5 recipe (M1 batch)
    "n640_b16": ("yolo11n.pt", "full_train_rfs", 640, 16, False),     # B recipe
    "n640_b16_ram": ("yolo11n.pt", "full_train_rfs", 640, 16, "ram"), # does RAM caching remove a CPU bottleneck?
    "n768_b16": ("yolo11n.pt", "full_train_rfs", 768, 16, False),     # B3
    "s640_b16": ("yolo11s.pt", "full_train_rfs", 640, 16, False),     # C1
    "26n640_b16": ("yolo26n.pt", "full_train_rfs", 640, 16, False),   # C3 (downloads yolo26n.pt)
}


def bench(name, pack, pool, work, device, workers):
    import torch
    from ultralytics import YOLO
    wts, lst, imgsz, batch, cache = CONFIGS[name]
    rec = {"train": lst, "val": "val_ci"}
    yml = data_yaml(pack, pool, rec, work, f"bench_{name}")
    n_train = sum(1 for ln in (pack / "lists" / f"{lst}.txt").read_text().splitlines() if ln.strip())
    marks = {}
    m = YOLO(str(pack / "weights" / wts) if (pack / "weights" / wts).exists() else wts)
    m.add_callback("on_train_epoch_start", lambda t: marks.setdefault("t0", time.time()))
    m.add_callback("on_train_epoch_end", lambda t: marks.setdefault("t1", time.time()))
    m.add_callback("on_fit_epoch_end", lambda t: marks.setdefault("t2", time.time()))
    dev = int(device)
    torch.cuda.reset_peak_memory_stats(dev)
    t = time.time()
    m.train(data=str(yml), epochs=1, imgsz=imgsz, batch=batch, device=device, workers=workers, amp=True,
            cache=cache, seed=0, deterministic=True, project=str(work / "bench_runs"), name=f"{name}_gpu{device}", exist_ok=True,
            plots=False, verbose=False, val=True)
    tr = marks["t1"] - marks["t0"]; va = marks["t2"] - marks["t1"]
    return {"config": name, "weights": wts, "imgsz": imgsz, "batch": batch, "cache": cache, "train_images": n_train,
            "train_epoch_s": round(tr, 1), "train_img_per_s": round(n_train / tr, 1), "val_s_450img": round(va, 1),
            "wall_incl_setup_s": round(time.time() - t, 1),
            "peak_gpu_mem_reserved_gb": round(torch.cuda.max_memory_reserved(dev) / 1e9, 2),
            "note": "single epoch incl. warm-up; first-epoch throughput is a slight underestimate"}


def main():
    ap = argparse.ArgumentParser()
    for k in ("pack", "pool", "work"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    ap.add_argument("--configs", default=",".join(CONFIGS)); ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--tag", default="single")
    a = ap.parse_args()
    import psutil
    out = {"tag": a.tag, "device": a.device, "workers": a.workers, "env": env_info(),
           "cpu_count": psutil.cpu_count(), "ram_gb": round(psutil.virtual_memory().total / 1e9, 1), "results": []}
    for c in a.configs.split(","):
        try:
            out["results"].append(bench(c, a.pack, a.pool, a.work, a.device, a.workers))
        except Exception as e:  # report, do not hide
            out["results"].append({"config": c, "error": repr(e)[:500]})
        print(json.dumps(out["results"][-1]), flush=True)
    dst = a.work / "benchmark" / f"bench_{a.tag}_gpu{a.device}.json"
    dst.parent.mkdir(parents=True, exist_ok=True); dst.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
