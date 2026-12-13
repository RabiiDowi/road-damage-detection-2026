"""Drive the Kaggle runs from this Mac with the official Kaggle CLI (no credentials handled here).

The CLI lives outside the project (~/.local/kaggle-cli) and authenticates itself from ~/.kaggle
(`kaggle auth login`, or an API token in ~/.kaggle/access_token). Non-secret settings (username,
dataset slug) are kept in ~/.kaggle/rdd_ops.json, outside the repository.

Commands
  whoami                      check authentication, list your datasets and notebooks
  setup --user U --dataset U/slug     write ~/.kaggle/rdd_ops.json
  quota                       GPU quota
  push --mode bench|check|train [--queue A4_full640_rfs:0,A5_full640_norfs:0] [--budget 8.5] [--resume]
                              build a run folder and `kaggle kernels push` it to the automation notebook
                              (a separate notebook, default slug rdd-auto: your own notebooks are never touched)
  status [--version N]        status of the latest (or given) version
  logs [--follow]             execution log
  fetch [--version N]         download that version's output to outputs/kaggle/<slug>/v<N>/ and summarise
  checkpoint --from DIR       upload paused runs (runs/*/weights/last.pt + results) of a fetched output as
                              a new version of the private dataset <user>/rdd-checkpoints; the next
                              `push --resume` attaches it so those runs continue from their last epoch
  watch [--every 600]         poll status until the run finishes (prints one line per change)
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
KAGGLE = Path.home() / ".local/kaggle-cli/bin/kaggle"
SETTINGS = Path.home() / ".kaggle/rdd_ops.json"
NOTEBOOK = REPO / "ml/kaggle/rdd_kaggle.ipynb"
OUTROOT = REPO / "outputs/kaggle"
sys.path.insert(0, str(Path(__file__).resolve().parent))


def k(*args, check=True, capture=True) -> str:
    r = subprocess.run([str(KAGGLE), *args], capture_output=capture, text=True)
    out = (r.stdout or "") + (r.stderr or "")
    if check and r.returncode != 0:
        raise SystemExit(f"kaggle {' '.join(args)} failed:\n{out}")
    return out


def settings() -> dict:
    if not SETTINGS.exists():
        raise SystemExit(f"run: python {Path(__file__).name} setup --user <kaggle-username> --dataset <user>/<dataset-slug>")
    s = json.loads(SETTINGS.read_text())
    s.setdefault("kernel_slug", "rdd-auto")
    s["kernel"] = f"{s['user']}/{s['kernel_slug']}"
    s.setdefault("checkpoint_dataset", f"{s['user']}/rdd-checkpoints")
    return s


def notebook_with(mode: str, queue: list, budget: float, cache: str) -> dict:
    nb = json.loads(NOTEBOOK.read_text())
    cfg = next(c for c in nb["cells"] if c["cell_type"] == "code")
    src = "".join(cfg["source"]) if isinstance(cfg["source"], list) else cfg["source"]
    src = re.sub(r'^MODE = .*$', f'MODE = "{mode}"', src, flags=re.M)
    src = re.sub(r'^QUEUE = .*$', f"QUEUE = {queue!r}", src, flags=re.M)
    src = re.sub(r'^TIME_BUDGET_H = .*$', f"TIME_BUDGET_H = {budget}", src, flags=re.M)
    src = re.sub(r'^CACHE = .*$', f'CACHE = "{cache}"', src, flags=re.M)
    cfg["source"] = src
    return nb




def cmd_push(a, s):
    from experiments import EXPERIMENTS
    queue = []
    for item in filter(None, (a.queue or "").split(",")):
        exp, _, seed = item.partition(":")
        if exp not in EXPERIMENTS:
            raise SystemExit(f"unknown experiment {exp}; choose from {sorted(EXPERIMENTS)}")
        queue.append((exp, int(seed or 0)))
    if a.mode == "train" and not queue:
        raise SystemExit("--queue is required for --mode train")
    st = k("kernels", "status", s["kernel"], check=False).lower()
    if ("running" in st or "queued" in st) and not a.force:
        raise SystemExit(f"{s['kernel']} is still running/queued; refusing to push (use --force to override):\n{st}")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    d = OUTROOT / "pushes" / stamp
    d.mkdir(parents=True)
    (d / "rdd_auto.ipynb").write_text(json.dumps(notebook_with(a.mode, queue, a.budget, a.cache), indent=1))
    meta = {"id": s["kernel"], "title": s["kernel_slug"], "code_file": "rdd_auto.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "machine_shape": a.accelerator, "dataset_sources": [s["dataset"]] + s.get("extra_datasets", []) + ([s["checkpoint_dataset"]] if a.resume else []),
            "competition_sources": [], "kernel_sources": [], "model_sources": []}
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    (d / "push_request.json").write_text(json.dumps({"mode": a.mode, "queue": queue, "budget_h": a.budget,
                                                     "cache": a.cache, "accelerator": a.accelerator, "resume": a.resume}, indent=1))
    print(k("kernels", "push", "-p", str(d), "--accelerator", a.accelerator))
    print(f"pushed {s['kernel']} ({a.mode}, queue={queue}); request saved in {d.relative_to(REPO)}")


def cmd_fetch(a, s):
    ref = s["kernel"] + (f"/{a.version}" if a.version else "")
    status = k("kernels", "status", ref, check=False)
    dst = OUTROOT / s["kernel_slug"] / (f"v{a.version}" if a.version else time.strftime("latest-%Y%m%d-%H%M%S"))
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "status.txt").write_text(status)
    pattern = a.pattern or r"^(results|benchmark|logs|weights|runs)/|download_bundle\.zip|\.log$"
    print(k("kernels", "output", ref, "-p", str(dst), "--file-pattern", pattern, "-o", "-q", check=False)[-2000:])
    summarise(dst)


def summarise(dst: Path):
    for f in sorted(dst.glob("**/benchmark/*.json")):
        b = json.loads(f.read_text())
        print(f"\n{f.name}: {b['env'].get('gpus')} CPUs {b['cpu_count']} RAM {b['ram_gb']} GB")
        for r in b["results"]:
            print("  ", {x: r.get(x) for x in ("config", "train_img_per_s", "train_epoch_s", "val_s_450img",
                                                "peak_gpu_mem_reserved_gb", "error")})
    for f in sorted(dst.glob("**/results/*.json")):
        r = json.loads(f.read_text())
        if f.name == "parity.json":
            print("parity:", {w: v["diff"] for w, v in r.items()}); continue
        t = {n: (v["overall"]["mAP50"], v["operating_point"]["all"]["f1"]) for n, v in r.get("test", {}).items()}
        print(f"{r['run']}: {r['status']} {r.get('message', '')} test (mAP50, F1@.25) {t}")


def cmd_checkpoint(a, s):
    src = Path(a.src).resolve()
    stage = OUTROOT / "checkpoint_stage"
    shutil.rmtree(stage, ignore_errors=True)
    n = 0
    for r in src.glob("**/results/*_s*.json"):
        res = json.loads(r.read_text())
        if res.get("status") != "paused":
            continue
        run_dir = next(src.glob(f"**/runs/{res['run']}"), None)
        if run_dir is None or not (run_dir / "weights/last.pt").exists():
            print("missing last.pt for", res["run"]); continue
        shutil.copytree(run_dir, stage / "runs" / res["run"], ignore=shutil.ignore_patterns("*.jpg", "*.png"))
        (stage / "results").mkdir(parents=True, exist_ok=True)
        shutil.copy2(r, stage / "results" / r.name)
        n += 1
    if not n:
        raise SystemExit("no paused runs with last.pt found")
    meta = {"title": s["checkpoint_dataset"].split("/")[1], "id": s["checkpoint_dataset"], "licenses": [{"name": "CC-BY-4.0"}]}
    (stage / "dataset-metadata.json").write_text(json.dumps(meta, indent=1))
    exists = k("datasets", "status", s["checkpoint_dataset"], check=False)
    if "ready" in exists.lower():
        print(k("datasets", "version", "-p", str(stage), "-m", f"checkpoints {time.strftime('%Y-%m-%d %H:%M')}", "-r", "tar", "-d"))
    else:
        print(k("datasets", "create", "-p", str(stage), "-r", "tar"))
    print(f"uploaded {n} paused run(s) to {s['checkpoint_dataset']} (private); next: push --mode train --resume --queue ...")


def cmd_watch(a, s):
    last = None
    while True:
        st = k("kernels", "status", s["kernel"], check=False).strip()
        if st != last:
            print(time.strftime("%H:%M"), st, flush=True); last = st
        if re.search(r"complete|error|cancel", st, re.I):
            return
        time.sleep(a.every)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("whoami"); sp.add_parser("quota")
    p = sp.add_parser("setup"); p.add_argument("--user", required=True); p.add_argument("--dataset", required=True)
    p.add_argument("--kernel-slug", default="rdd-auto")
    p = sp.add_parser("push"); p.add_argument("--mode", choices=["check", "bench", "train"], required=True)
    p.add_argument("--queue", default=""); p.add_argument("--budget", type=float, default=8.5)
    p.add_argument("--cache", default="False"); p.add_argument("--accelerator", default="NvidiaTeslaT4")
    p.add_argument("--resume", action="store_true"); p.add_argument("--force", action="store_true")
    p = sp.add_parser("status"); p.add_argument("--version", type=int)
    p = sp.add_parser("logs"); p.add_argument("--follow", action="store_true"); p.add_argument("--version", type=int)
    p = sp.add_parser("fetch"); p.add_argument("--version", type=int); p.add_argument("--pattern")
    p = sp.add_parser("checkpoint"); p.add_argument("--from", dest="src", required=True)
    p = sp.add_parser("watch"); p.add_argument("--every", type=int, default=600)
    a = ap.parse_args()
    if not KAGGLE.exists():
        raise SystemExit(f"Kaggle CLI not found at {KAGGLE}")
    if a.cmd == "setup":
        SETTINGS.parent.mkdir(mode=0o700, exist_ok=True)
        SETTINGS.write_text(json.dumps({"user": a.user, "dataset": a.dataset, "kernel_slug": a.kernel_slug}, indent=1))
        print("wrote", SETTINGS); return
    if a.cmd == "whoami":
        print(k("datasets", "list", "-m", check=False)); print(k("kernels", "list", "-m", check=False)); return
    if a.cmd == "quota":
        print(k("quota", check=False)); return
    s = settings()
    ref = s["kernel"] + (f"/{a.version}" if getattr(a, "version", None) else "")
    if a.cmd == "status":
        print(k("kernels", "status", ref, check=False))
    elif a.cmd == "logs":
        subprocess.run([str(KAGGLE), "kernels", "logs", ref, *(["-f"] if a.follow else [])])
    else:
        {"push": cmd_push, "fetch": cmd_fetch, "checkpoint": cmd_checkpoint, "watch": cmd_watch}[a.cmd](a, s)


if __name__ == "__main__":
    main()
