# Running the experiments on Kaggle (free GPU)

Everything Kaggle needs is in one file: `data/processed/kaggle_upload/rdd_kaggle_pack.zip`
(images, labels, split lists, code, weights, checksums). Nothing in it is needed by the local app.

## One-time setup (≈ 15 min)

1. **Account**: sign up at kaggle.com.
2. **Phone verification** (required for GPUs and internet): *Your profile picture → Settings →
   Phone verification*.
3. **Upload the dataset**:
   1. *Create → New Dataset*.
   2. Drag in `rdd_kaggle_pack.zip`.
   3. Title it `rdd-kaggle-pack` and keep it **Private** → *Create*.

   Kaggle may unpack the zip or keep it; the notebook handles both. Upload ≈ 1.04 GB, then a few
   minutes of processing.
4. **Create the notebook**:
   1. *Create → New Notebook → File → Import Notebook* → `ml/kaggle/rdd_kaggle.ipynb`
      (it is also inside the pack under `code/`).
   2. In the right-hand panel *Session options*:
      - **Accelerator → GPU T4 x2**
      - **Internet → On** (needed to `pip install` the pinned Ultralytics)
   3. *Add Input → Datasets → Your Work → rdd-kaggle-pack*.

## Run 1: check + benchmark (≈ 30–45 GPU-minutes)

1. In the first code cell keep `MODE = "bench"`.
2. *Save Version → Save & Run All (Commit) → Save*. It runs in the background; you may close the
   browser.
3. When finished:
   1. Open the version → **Output** tab → download `download_bundle.zip`. Alternatively,
      `kaggle kernels output <user>/<notebook> -p outputs/kaggle/bench`.
   2. Put it in `outputs/kaggle/bench/` locally and tell me.

   I will turn the measured speeds into a schedule.

What the run checks, and stops on if something is wrong:
- pip did not replace Kaggle's CUDA torch;
- Ultralytics is exactly 8.4.231;
- the GPU really executes kernels;
- the dataset checksums match;
- **parity**: the deployed and baseline models score the same on the fixed test set on CUDA as on
  your Mac (`results/parity.json`; tolerance 0.005 mAP).

## Training runs

1. Set `MODE = "train"` and the `QUEUE`, e.g. `[("A4_full640_rfs", 0), ("A5_full640_norfs", 0)]`.
   With T4 x2, two runs train at once (one per GPU).
2. Commit as above.

Each run writes the following to `/kaggle/working`, which is saved as the version output:

| Path | Contents |
|---|---|
| `runs/<exp>_s<seed>/weights/last.pt` | updated every epoch |
| `weights/<exp>_s<seed>.pt` | best checkpoint, when complete |
| `results/<exp>_s<seed>.json` | recipe, environment, timing, test-set metrics on `test_ci` and `test_japan` |

**Session limits and resuming.** Training pauses cleanly before `TIME_BUDGET_H` (default 8.5 h).
To continue:
1. *Add Input → Your Work → Notebooks →* this notebook (its latest version's output).
2. Commit again with the **same QUEUE**.

Finished runs are skipped. Paused runs resume from their `last.pt`, with the optimizer state and
epoch counter, exactly as the local `run_full.sh` resume did. If a session is killed hard, the
last saved epoch is still in the output.

**Quota.** Kaggle grants roughly 30 GPU-hours per week (shown at *Settings → Quotas*). T4 x2
counts as one GPU session. Commits use quota while running.

## Rules (so results stay scientific)

- Compare Kaggle runs **only with Kaggle runs**. The A0/A4 reproductions are the cloud anchors.
- Model selection uses val only (`val_ci`, or `val_ci_japan` for runs that include Japan). The
  test lists are evaluated once per finished run.
- Paid GPUs are not used without explicit approval.
- Nothing from Kaggle replaces the deployed model until a final model is chosen. Calibration
  stays out of the app until then.

## Automated workflow (official Kaggle CLI, driven from this Mac)

**Where things live:**
- **CLI:** Kaggle CLI 2.2.5 is installed outside the project at `~/.local/kaggle-cli` (plus `six`,
  a dependency missing from that release).
- **Credentials:** stored by the CLI in `~/.kaggle`, outside the repository. `.gitignore`
  additionally blocks `kaggle.json`, `access_token` and `.kaggle/`.
- **Settings:** username and dataset slug are kept in `~/.kaggle/rdd_ops.json`. They are not
  secret.

**Authentication** (once, done by you):

    ~/.local/kaggle-cli/bin/kaggle auth login

Alternative: generate a token at kaggle.com → Settings → API, then save it yourself to
`~/.kaggle/access_token` and run `chmod 600 ~/.kaggle/access_token`. Revoke with
`kaggle auth revoke`.

**Commands** (`python ml/kaggle/kaggle_ops.py <cmd>`):

| Command | Purpose |
|---|---|
| `whoami`, `quota` | Check the login, list your datasets and notebooks, show GPU quota |
| `setup --user U --dataset U/slug` | Write `~/.kaggle/rdd_ops.json` once |
| `push --mode bench\|check\|train --queue EXP:SEED,...` | New version of the private automation notebook `rdd-auto` on GPU T4 x2. Notebooks you created in the browser are never modified. Refuses to push while `rdd-auto` is still running. |
| `status`, `logs [--follow]`, `watch` | Monitor the run |
| `fetch` | Download results, weights, run CSVs and logs to `outputs/kaggle/rdd-auto/…` and print a summary |
| `checkpoint --from outputs/kaggle/rdd-auto/<dir>` | Upload paused runs' `last.pt` to the private dataset `rdd-checkpoints` |
| `push --mode train --resume --queue …` | Attach `rdd-checkpoints` so paused runs resume from their last epoch |

**Not available through the official CLI** (as of 2.2.5):
- stopping a running notebook: use the web UI;
- picking up live files from a run that has not finished: `output` returns only a finished
  version's output.
