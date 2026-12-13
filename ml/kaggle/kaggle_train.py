"""Train one (experiment, seed) on Kaggle with checkpoint/resume support, then evaluate it.

* Writes everything under --work (default /kaggle/working, which Kaggle saves as the notebook output):
    runs/<exp>_s<seed>/            Ultralytics run dir (last.pt is written every epoch = resumable)
    weights/<exp>_s<seed>.pt       best.pt copy once the run is complete
    results/<exp>_s<seed>.json     recipe, environment, timing, status, test metrics
* Graceful pause: if the next epoch would not finish before --deadline (unix time), training is
  stopped right after last.pt was saved and status "paused" is recorded. Next session: attach the
  previous version's output as an input; the run dir is found under /kaggle/input and resumed.
* Never overwrites a completed result.

Usage: python kaggle_train.py --exp A4_full640_rfs --seed 0 --pack /path/pack --pool /path/pool --device 0
"""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from experiments import EXPERIMENTS, TEST_LISTS  # noqa: E402
from eval_lists import NAMES, evaluate  # noqa: E402


class Pause(Exception):
    pass


def env_info() -> dict:
    import cv2
    import numpy
    import torch
    import ultralytics
    d = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
         "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
         "ultralytics": ultralytics.__version__, "numpy": numpy.__version__, "opencv": cv2.__version__}
    if torch.cuda.is_available():
        d["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    return d


def abs_list(pack: Path, pool: Path, name: str, work: Path) -> Path:
    names = [ln.strip() for ln in (pack / "lists" / f"{name}.txt").read_text().splitlines() if ln.strip()]
    dst = work / "lists" / f"{name}.txt"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(str(pool / "images" / n) for n in names) + "\n")
    return dst


def data_yaml(pack: Path, pool: Path, rec: dict, work: Path, run: str) -> Path:
    import yaml
    tr, va = abs_list(pack, pool, rec["train"], work), abs_list(pack, pool, rec["val"], work)
    y = work / "data" / f"{run}.yaml"
    y.parent.mkdir(parents=True, exist_ok=True)
    y.write_text(yaml.safe_dump({"path": str(work), "train": str(tr), "val": str(va),
                                 "names": dict(enumerate(NAMES))}, sort_keys=False))
    return y


def find_previous(run: str, work: Path, inputs: Path) -> Path | None:
    """Most advanced last.pt for this run: in /kaggle/working, else in an attached previous output."""
    cands = [work / "runs" / run / "weights" / "last.pt"]
    if inputs.exists():
        cands += list(inputs.glob(f"**/runs/{run}/weights/last.pt"))
    cands = [c for c in cands if c.exists()]
    if not cands:
        return None
    import torch
    def ep(p):
        try:
            return torch.load(p, map_location="cpu", weights_only=False).get("epoch", -1)
        except Exception:
            return -1
    return max(cands, key=ep)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=sorted(EXPERIMENTS)); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pack", type=Path, required=True); ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--work", type=Path, default=Path("/kaggle/working"))
    ap.add_argument("--inputs", type=Path, default=Path("/kaggle/input"))
    ap.add_argument("--device", default="0"); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cache", default="False", help="False | ram | disk")
    ap.add_argument("--deadline", type=float, default=0, help="unix time by which training must have paused (0 = none)")
    ap.add_argument("--epochs", type=int, default=None, help="override (smoke tests only)")
    ap.add_argument("--fraction", type=float, default=1.0, help="override (smoke tests only)")
    ap.add_argument("--amp", default="True")
    a = ap.parse_args()

    rec = dict(EXPERIMENTS[a.exp]); run = f"{a.exp}_s{a.seed}"
    if a.epochs:
        rec["epochs"] = a.epochs
    res_file = a.work / "results" / f"{run}.json"
    res_file.parent.mkdir(parents=True, exist_ok=True)
    prev_files = [res_file] if res_file.exists() else (sorted(a.inputs.glob(f"**/results/{run}.json")) if a.inputs.exists() else [])
    prev = json.loads(prev_files[0].read_text()) if prev_files else {}   # carry timing history across sessions
    if prev.get("status") == "complete":
        print(f"[{run}] already complete, skipping"); return
    sessions = prev.get("sessions", [])

    from ultralytics import YOLO
    yml = data_yaml(a.pack, a.pool, rec, a.work, run)
    last = find_previous(run, a.work, a.inputs)
    run_dir = a.work / "runs" / run
    if last is not None and last.parent.parent != run_dir:          # restore an attached previous output
        shutil.copytree(last.parent.parent, run_dir, dirs_exist_ok=True)
        last = run_dir / "weights" / "last.pt"

    t_start, epoch_t = time.time(), []
    def on_train_epoch_start(tr):
        tr._ep_t0 = time.time()
    def on_fit_epoch_end(tr):
        epoch_t.append(time.time() - getattr(tr, "_ep_t0", time.time()))
        final = tr.epoch + 1 >= tr.epochs or tr.stop
        if a.deadline and not final and time.time() + 1.25 * max(epoch_t[-3:]) + 120 > a.deadline:
            raise Pause(f"paused after epoch {tr.epoch + 1}/{tr.epochs}")

    status, msg = "complete", ""
    try:
        if last is not None:
            print(f"[{run}] resuming from {last}")
            model = YOLO(str(last))
        else:
            w = a.pack / "weights" / rec["model"]
            model = YOLO(str(w) if w.exists() else rec["model"])
        model.add_callback("on_train_epoch_start", on_train_epoch_start)
        model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
        if last is not None:
            model.train(resume=True)
        else:
            model.train(data=str(yml), epochs=rec["epochs"], imgsz=rec["imgsz"], batch=rec["batch"], device=a.device,
                        workers=a.workers, patience=rec["patience"], optimizer=rec["optimizer"], cos_lr=rec["cos_lr"],
                        close_mosaic=rec["close_mosaic"], amp=a.amp == "True", seed=a.seed, deterministic=True,
                        cache={"False": False}.get(a.cache, a.cache), fraction=a.fraction, project=str(a.work / "runs"),
                        name=run, exist_ok=True, plots=True, verbose=True)
    except Pause as e:
        status, msg = "paused", str(e)
    sessions.append({"started": t_start, "ended": time.time(), "epochs_this_session": len(epoch_t),
                     "mean_epoch_s": round(sum(epoch_t) / len(epoch_t), 1) if epoch_t else None, "status": status})
    out = {"run": run, "exp": a.exp, "seed": a.seed, "recipe": rec, "status": status, "message": msg,
           "cache": a.cache, "workers": a.workers, "device": a.device, "env": env_info(), "sessions": sessions}
    if status == "complete":
        import pandas as pd
        best = run_dir / "weights" / "best.pt"
        (a.work / "weights").mkdir(exist_ok=True)
        shutil.copy2(best, a.work / "weights" / f"{run}.pt")
        df = pd.read_csv(run_dir / "results.csv"); df.columns = [c.strip() for c in df.columns]
        out["epochs_completed"] = int(df["epoch"].max())
        out["best_epoch_by_fitness"] = int(df.loc[df["metrics/mAP50-95(B)"].idxmax(), "epoch"])
        out["train_time_h"] = round(sum(s["ended"] - s["started"] for s in sessions) / 3600, 2)
        dev = a.device.split(",")[0]
        out["test"] = {t: evaluate(str(best), a.pool, a.pack / "lists" / f"{t}.txt", rec["imgsz"], dev,
                                   a.work / "eval_work" / run) for t in TEST_LISTS if (a.pack / "lists" / f"{t}.txt").exists()}
        shutil.rmtree(a.work / "eval_work" / run, ignore_errors=True)
    res_file.write_text(json.dumps(out, indent=1))
    print(f"[{run}] {status} {msg}")


if __name__ == "__main__":
    main()
