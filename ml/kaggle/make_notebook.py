"""Generate ml/kaggle/rdd_kaggle.ipynb (keeps the notebook reviewable as plain Python here)."""
import json
from pathlib import Path

cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})  # noqa: E731
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],  # noqa: E731
                               "source": s.strip("\n")})

md("""
# Road-damage detection: Kaggle GPU runs
Set `MODE` below, then **Save Version → Save & Run All (Commit)** so the run continues in the background
and `/kaggle/working` is saved as this version's output.
* `check`  environment + dependency check + CUDA/MPS parity on the fixed test set (~10 min)
* `bench`  check + 1-epoch GPU benchmark of every recipe (~30-40 min). **Run this first.**
* `train`  check + the `QUEUE` of (experiment, seed) runs, pausing safely before `TIME_BUDGET_H`

To resume after a pause/timeout: *Add Input → Your Work → this notebook's previous version* and commit again
with the same QUEUE; finished runs are skipped and paused ones resume from `last.pt`.
""")
code("""
MODE = "bench"                        # "check" | "bench" | "train"
QUEUE = [("A4_full640_rfs", 0)]       # (experiment, seed) pairs from experiments.py, run in this order
TIME_BUDGET_H = 8.5                   # training stops (resumably) before this many hours of session time
CACHE = "False"                       # "False" | "ram"  (choose from the benchmark)
PIN_ULTRALYTICS = "8.4.231"           # same version as the local project (requirements-lock.txt)
import time; SESSION_START = time.time()
""")
code("""
# 1. Dependencies: pin Ultralytics to the local version without touching Kaggle's CUDA build of torch
import subprocess, sys, json
def sh(c): print(subprocess.run(c, shell=True, capture_output=True, text=True).stdout[-3000:])
torch_before = subprocess.run([sys.executable, "-c", "import torch;print(torch.__version__)"], capture_output=True, text=True).stdout.strip()
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"ultralytics=={PIN_ULTRALYTICS}"], capture_output=True, text=True)
print(r.stdout[-2000:], r.stderr[-2000:])
torch_after = subprocess.run([sys.executable, "-c", "import torch;print(torch.__version__)"], capture_output=True, text=True).stdout.strip()
print("torch before/after pip:", torch_before, torch_after)
assert torch_before == torch_after, "pip changed torch - restart the session and pin torch"
""")
code("""
# 2. Environment check
import torch, ultralytics, platform, psutil, shutil as _sh
sh("nvidia-smi")
print("python", platform.python_version(), "| torch", torch.__version__, "| CUDA", torch.version.cuda,
      "| cuDNN", torch.backends.cudnn.version(), "| ultralytics", ultralytics.__version__)
assert ultralytics.__version__ == PIN_ULTRALYTICS
assert torch.cuda.is_available(), "No GPU: Settings -> Accelerator -> GPU T4 x2"
N_GPU = torch.cuda.device_count()
for i in range(N_GPU):
    cap = torch.cuda.get_device_capability(i)
    print(f"GPU{i}", torch.cuda.get_device_name(i), "sm_%d%d" % cap, round(torch.cuda.get_device_properties(i).total_memory / 1e9, 1), "GB")
    assert f"sm_{cap[0]}{cap[1]}" in torch.cuda.get_arch_list() or cap >= (7, 0), f"this torch build lacks sm_{cap[0]}{cap[1]}"
    x = torch.randn(256, 256, device=f"cuda:{i}"); assert torch.isfinite(x @ x).all()   # real kernel launch
print("CPUs", psutil.cpu_count(), "| RAM", round(psutil.virtual_memory().total / 1e9, 1), "GB | disk free",
      round(_sh.disk_usage("/kaggle/working").free / 1e9, 1), "GB")
""")
code("""
# 3. Locate the dataset package, verify it, copy the image pool to local disk (timed, parallel)
#    Kaggle's /kaggle/input is network-backed: every file access has latency, so we (a) never walk the
#    25,960-file pool to find the package and (b) copy with many threads instead of one file at a time.
import hashlib, zipfile, os, json, sys, shutil as _sh, time as _t
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
IN = Path(os.environ.get("RDD_INPUT", "/kaggle/input")); WORK = Path(os.environ.get("RDD_WORK", "/kaggle/working"))
LOCAL = Path(os.environ.get("RDD_LOCAL", "/tmp/rdd")); THREADS = 64
T = {}; t0 = _t.time()
def find(name, max_depth=5):                       # shallow search: stat one candidate per directory level
    for d in range(1, max_depth + 1):
        hits = sorted(IN.glob("/".join(["*"] * d) + "/" + name))
        if hits: return hits
    return []
sums = find("SHA256SUMS")
if not sums:                                       # Kaggle kept the zip unextracted
    z = find("rdd_kaggle_pack*.zip"); assert z, "dataset not attached: Add Input -> your rdd dataset"
    if not (LOCAL / "pack/SHA256SUMS").exists():
        zipfile.ZipFile(z[0]).extractall(LOCAL / "pack")
    sums = sorted((LOCAL / "pack").glob("SHA256SUMS"))
PACK = sums[0].parent; T["locate_s"] = round(_t.time() - t0, 1); t0 = _t.time()
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
entries = [ln.split() for ln in sums[0].read_text().splitlines() if ln.strip()]
with ThreadPoolExecutor(16) as ex:
    bad = [rel for (h, rel), got in zip(entries, ex.map(lambda e: sha(PACK / e[1]), entries)) if got != h]
assert not bad, f"checksum mismatch: {bad}"
T["checksums_s"] = round(_t.time() - t0, 1); t0 = _t.time()

STATS = json.loads((PACK / "stats.json").read_text())
POOL = LOCAL / "pool"; done_flag = LOCAL / "pool.complete"
if not done_flag.exists():                         # idempotent: a re-run after an interrupted copy restarts cleanly
    _sh.rmtree(POOL, ignore_errors=True)
    names = [n for n in os.listdir(PACK / "pool/images") if n.endswith(".jpg")]
    T["list_dir_s"] = round(_t.time() - t0, 1); t0 = _t.time()
    for sub in ("images", "labels"): (POOL / sub).mkdir(parents=True, exist_ok=True)
    LBL = find("labels.json")                      # private rdd-labels dataset: all labels in one file
    jobs = [(PACK / "pool/images" / n, POOL / "images" / n) for n in names]
    if LBL:
        labels = json.loads(LBL[0].read_text())
        assert sorted(labels) == sorted(n[:-4] for n in names), "labels.json does not match the image pool"
        lab_bytes = 0
        for stem, txt in labels.items():
            b = txt.encode(); (POOL / "labels" / f"{stem}.txt").write_bytes(b); lab_bytes += len(b)
        T["labels_source"] = str(LBL[0].parent.name); T["labels_s"] = round(_t.time() - t0, 1); t0 = _t.time()
    else:
        jobs += [(PACK / "pool/labels" / (n[:-4] + ".txt"), POOL / "labels" / (n[:-4] + ".txt")) for n in names]
        lab_bytes = 0
    def cp(job):
        src, dst = job; b = src.read_bytes(); dst.write_bytes(b); return len(b)
    copied = 0
    with ThreadPoolExecutor(THREADS) as ex:
        for i, nbytes in enumerate(ex.map(cp, jobs, chunksize=64), 1):
            copied += nbytes
            if i % 5000 == 0: print(f"  copied {i}/{len(jobs)} files, {copied/1e6:.0f} MB, {_t.time()-t0:.0f}s", flush=True)
    copied += lab_bytes
    T["copy_s"] = round(_t.time() - t0, 1); T["copy_MB"] = round(copied / 1e6)
    t0 = _t.time()
    # integrity: exact file count, every listed image has an image + label, sizes on disk == bytes read,
    # and (if the package provides it) a SHA-256 of every pool file, computed on fast local disk
    assert len(names) == STATS["pool_images"], (len(names), STATS["pool_images"])
    assert sum(f.stat().st_size for f in (POOL / "images").iterdir()) + \
           sum(f.stat().st_size for f in (POOL / "labels").iterdir()) == copied
    listed = {ln.strip() for f in (PACK / "lists").glob("*.txt") for ln in f.read_text().splitlines() if ln.strip()}
    miss = [n for n in listed if not (POOL / "images" / n).exists() or not (POOL / "labels" / (n[:-4] + ".txt")).exists()]
    assert not miss, f"{len(miss)} listed images missing, e.g. {miss[:3]}"
    PSUMS = find("POOL_SHA256SUMS")
    if PSUMS:
        pe = [ln.split() for ln in PSUMS[0].read_text().splitlines() if ln.strip()]
        assert len(pe) == 2 * len(names), "POOL_SHA256SUMS does not cover every image and label"
        with ThreadPoolExecutor(8) as ex:
            badp = [rel for (h, rel), got in zip(pe, ex.map(lambda e: sha(POOL / e[1]), pe)) if got != h]
        assert not badp, f"pool checksum mismatch: {badp[:5]}"
        T["pool_sha256_files"] = len(pe)
    T["verify_s"] = round(_t.time() - t0, 1)
    done_flag.write_text(json.dumps(T))
_lbl = find("labels.json")
CODE = _lbl[0].parent if _lbl and (_lbl[0].parent / "kaggle_train.py").exists() else PACK / "code"
sys.path.insert(0, str(CODE)); T["code_dir"] = str(CODE)
PACKX = PACK                                       # pack + optional expansion (US, China MotorBike) lists
EXP = find("expansion_labels.json")
if EXP:
    ed, t0 = EXP[0].parent, _t.time(); eflag = LOCAL / "expansion.complete"
    if not eflag.exists():
        z = ed / "expansion_images.zip"
        if z.exists():
            zipfile.ZipFile(z).extractall(POOL / "images")
        else:                                      # Kaggle unpacked the zip into a folder
            srcs = [p for p in ed.rglob("*.jpg")]
            with ThreadPoolExecutor(THREADS) as ex:
                list(ex.map(lambda q: (POOL / "images" / q.name).write_bytes(q.read_bytes()), srcs))
        elab = json.loads(EXP[0].read_text())
        for stem, txt in elab.items():
            (POOL / "labels" / f"{stem}.txt").write_bytes(txt.encode())
        es = [ln.split() for ln in (ed / "EXPANSION_SHA256SUMS").read_text().splitlines() if ln.strip()]
        with ThreadPoolExecutor(8) as ex:
            bade = [rel for (h, rel), got in zip(es, ex.map(lambda e: sha(POOL / e[1]), es)) if got != h]
        assert not bade, f"expansion checksum mismatch: {bade[:5]}"
        assert len(es) == 2 * len(elab), "EXPANSION_SHA256SUMS must cover every image and label"
        eflag.write_text(str(len(elab)))
    PACKX = LOCAL / "packx"; (PACKX / "lists").mkdir(parents=True, exist_ok=True)
    # Kaggle drops sub-folders on upload, so the expansion lists also ship as flat files in rdd-labels
    # (checksummed in LISTS_SHA256SUMS); a lists/ folder inside rdd-expansion is used if present.
    for f in [*(PACK / "lists").glob("*.txt"), *(ed / "lists").glob("*.txt")]:
        _sh.copy2(f, PACKX / "lists" / f.name)
    LS = find("LISTS_SHA256SUMS")
    if LS:
        for h, rel in (ln.split() for ln in LS[0].read_text().splitlines() if ln.strip()):
            src = LS[0].parent / rel
            assert sha(src) == h, f"list checksum mismatch: {rel}"
            _sh.copy2(src, PACKX / "lists" / rel)
        T["expansion_lists"] = "rdd-labels (verified)"
    if not (PACKX / "weights").exists():
        (PACKX / "weights").symlink_to(PACK / "weights")
    T["expansion_s"] = round(_t.time() - t0, 1); T["expansion_files_verified"] = len(es) if "es" in dir() else "cached"
    print("expansion merged:", T["expansion_s"], "s")
# fail fast: every list a queued experiment needs must exist before any GPU time is spent
import experiments as _E
_need = {_E.EXPERIMENTS[e][k] for e, _ in QUEUE if e in _E.EXPERIMENTS for k in ("train", "val")}
_missing = sorted(n for n in _need if not (PACKX / "lists" / f"{n}.txt").exists())
assert not _missing, f"lists missing for the queued experiments: {_missing}"
assert all(e in _E.EXPERIMENTS for e, _ in QUEUE), "unknown experiment in QUEUE"
print("PACK", PACK, "| images", STATS["pool_images"], "| timings", T)
print(json.dumps(STATS["japan_split"], indent=1)[:1500])
""")
code("""
# 4. CUDA vs MPS parity: the shipped models on the byte-identical Czech+India test set
from eval_lists import evaluate
REF = {  # local Apple-M1 (MPS) results of ml/kaggle/eval_lists.py, see outputs/evaluation/kaggle_prep/
    "yolo11n_rdd_full640.pt": dict(imgsz=640, REF_PLACEHOLDER_FULL),
    "yolo11n_rdd.pt": dict(imgsz=512, REF_PLACEHOLDER_BASE),
}
parity = {}
for w, ref in REF.items():
    r = evaluate(str(PACK / "weights" / w), POOL, PACK / "lists/test_ci.txt", ref["imgsz"], 0, WORK / "parity_work")
    d = {k: round(r["overall"][k] - ref[k], 4) for k in ("mAP50", "mAP50_95")}
    parity[w] = {"cuda": r["overall"], "cuda_op_all": r["operating_point"]["all"], "mps_ref": ref, "diff": d}
    print(w, "CUDA", r["overall"], "| diff vs MPS", d)
(WORK / "results").mkdir(parents=True, exist_ok=True)
(WORK / "results/parity.json").write_text(json.dumps(parity, indent=1)); _sh.rmtree(WORK / "parity_work", ignore_errors=True)
if max(abs(v) for p in parity.values() for v in p["diff"].values()) > 0.005:
    print("WARNING: CUDA and MPS differ by more than 0.005 mAP - report this; compare cloud runs only with cloud runs")
""")
code("""
# 5. GPU benchmark (MODE == "bench"): 1 epoch per recipe on GPU0, then two jobs at once on two GPUs
if MODE == "bench":
    base = [sys.executable, str(CODE / "kaggle_bench.py"), "--pack", str(PACK), "--pool", str(POOL), "--work", str(WORK)]
    subprocess.run(base + ["--device", "0", "--tag", "single", "--workers", str(psutil.cpu_count())], check=False)
    if N_GPU >= 2:   # can we run two experiments at the same time (one per GPU) with the shared 4 CPUs?
        w = str(max(1, psutil.cpu_count() // 2))
        ps = [subprocess.Popen(base + ["--device", str(g), "--tag", "concurrent", "--workers", w, "--configs", "n640_b8,n640_b16"])
              for g in range(2)]
        [p.wait() for p in ps]
    for f in sorted((WORK / "benchmark").glob("*.json")):
        b = json.loads(f.read_text()); print("\\n==", f.name, "| CPUs", b["cpu_count"], "| RAM", b["ram_gb"])
        for r in b["results"]:
            print({k: r.get(k) for k in ("config", "train_img_per_s", "train_epoch_s", "val_s_450img", "peak_gpu_mem_reserved_gb", "error")})
    _sh.rmtree(WORK / "bench_runs", ignore_errors=True)
""")
code("""
# 6. Training queue (MODE == "train"): one job per GPU at a time, resumable, pauses before the budget
if MODE == "train":
    deadline = SESSION_START + TIME_BUDGET_H * 3600
    jobs, running = list(QUEUE), {}
    (WORK / "logs").mkdir(exist_ok=True)
    workers = str(max(1, psutil.cpu_count() // max(1, min(N_GPU, len(jobs)))))
    while jobs or running:
        for g in range(N_GPU):
            if g not in running and jobs and time.time() < deadline - 1800:
                exp, seed = jobs.pop(0)
                log = open(WORK / "logs" / f"{exp}_s{seed}.log", "a")
                cmd = [sys.executable, str(CODE / "kaggle_train.py"), "--exp", exp, "--seed", str(seed), "--pack", str(PACKX),
                       "--pool", str(POOL), "--work", str(WORK), "--device", str(g), "--workers", workers,
                       "--cache", CACHE, "--deadline", str(deadline)]
                running[g] = (f"{exp}_s{seed}", subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT))
                print(time.strftime("%H:%M"), "start", running[g][0], "on GPU", g)
        time.sleep(60); tick = locals().get("tick", 0) + 1; seen = locals().get("seen", {})
        if tick % 10 == 1:
            print(time.strftime("%H:%M"), "GPU util/mem:", subprocess.run("nvidia-smi --query-gpu=index,utilization.gpu,memory.used "
                  "--format=csv,noheader", shell=True, capture_output=True, text=True).stdout.strip().replace("\\n", " | "), flush=True)
        for g, (name, p) in list(running.items()):
            csv = WORK / "runs" / name / "results.csv"
            if csv.exists():
                rows = csv.read_text().splitlines()
                if len(rows) > 1 and seen.get(name) != len(rows):
                    seen[name] = len(rows); h = [c.strip() for c in rows[0].split(",")]; v = dict(zip(h, rows[-1].split(",")))
                    print(time.strftime("%H:%M"), f"HEALTH {name} epoch {v.get('epoch')} box {float(v['train/box_loss']):.3f} "
                          f"cls {float(v['train/cls_loss']):.3f} val_mAP50 {float(v['metrics/mAP50(B)']):.4f} "
                          f"val_mAP50-95 {float(v['metrics/mAP50-95(B)']):.4f}", flush=True)
            if p.poll() is not None:
                print(time.strftime("%H:%M"), name, "exit", p.returncode); del running[g]
        if not running and time.time() >= deadline - 1800:
            break
    print("not started (budget):", jobs)
""")
code("""
# 7. Summary of every run in this output (+ resumable runs carried over)
import pandas as pd
rows = []
for f in sorted((WORK / "results").glob("*_s*.json")):
    r = json.loads(f.read_text()); row = {"run": r["run"], "status": r["status"], "h": r.get("train_time_h")}
    for t, v in r.get("test", {}).items():
        row[f"{t} mAP50"] = v["overall"]["mAP50"]; row[f"{t} mAP50-95"] = v["overall"]["mAP50_95"]
        row[f"{t} F1@.25"] = v["operating_point"]["all"]["f1"]
        row[f"{t} transv AP50"] = v["per_class"].get("transverse_crack", {}).get("mAP50")
    rows.append(row)
print(pd.DataFrame(rows).to_string() if rows else "no training results yet")
""")
code("""
# 8. One zip of the small, important files for download (Output tab also keeps /kaggle/working itself)
import zipfile
with zipfile.ZipFile(WORK / "download_bundle.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for p in [*WORK.glob("results/*.json"), *WORK.glob("benchmark/*.json"), *WORK.glob("weights/*.pt"),
              *WORK.glob("runs/*/results.csv"), *WORK.glob("runs/*/args.yaml"), *WORK.glob("logs/*.log")]:
        z.write(p, p.relative_to(WORK))
print("bundle MB:", round((WORK / "download_bundle.zip").stat().st_size / 1e6, 1))
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
import sys  # noqa: E402
ref = json.loads(Path(sys.argv[1]).read_text()) if len(sys.argv) > 1 else None
src = json.dumps(nb, indent=1)
if ref:
    for key, tag in (("yolo11n_rdd_full640.pt", "REF_PLACEHOLDER_FULL"), ("yolo11n_rdd.pt", "REF_PLACEHOLDER_BASE")):
        o = ref[key]["overall"]
        src = src.replace(tag, f"mAP50={o['mAP50']}, mAP50_95={o['mAP50_95']}")
Path(__file__).with_name("rdd_kaggle.ipynb").write_text(src)
print("wrote rdd_kaggle.ipynb", "with" if ref else "WITHOUT", "reference values")
