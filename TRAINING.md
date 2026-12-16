# Two-day training plan (4 people, Kaggle T4 x2)

## Who runs what

| Person | `RUN` | Images | Model | Batch | Target steps |
|---|---|---|---|---|---|
| 1 | `cifar10` | CIFAR-10, 32×32 | 20M | 128 | 300k |
| 2 | `cifar10_cosine` | CIFAR-10, 32×32 | 20M | 128 | 300k |
| 3 | `celeba64` | CelebA faces, 64×64 | 20M | 64 | 200k |
| 4 | `bedroom64` | LSUN bedroom (200k subset), 64×64 | 20M | 64 | 200k |

Persons 1 and 2 differ only in the noise schedule, which gives the report a controlled comparison.
Compare them at the same step, using the `ema_XXXXXXX.pt` snapshots saved every 25k steps.

Targets are ceilings. A session stops at `MAX_HOURS` even if the target is not reached.
Rough expectation after ~20 h (**not measured on T4 yet**): 190k–260k steps for CIFAR-10 and
around 110k for the 64×64 runs. The smoke test prints the real speed.

## Before starting

1. Push this code to GitHub (the notebook clones it).
2. Each person: phone-verify the Kaggle account (needed for GPU and internet) and check that at
   least 25 GPU hours of weekly quota remain.
3. Import `notebook/kaggle/kaggle_train.ipynb` (hoặc `notebook/colab/colab_train.ipynb` trên Colab), set Accelerator = **GPU T4 x2**, Internet = **On**.
4. Add the dataset: person 3 `jessicali9530/celeba-dataset`; person 4 an LSUN bedroom image
   dataset (search Kaggle for "lsun bedroom"; set `SOURCE` if it is not found automatically).

## Schedule

| When | Settings | Time |
|---|---|---|
| Day 1 morning: smoke test, interactive | `MODE='smoke'` | ~20 min |
| Day 1: session 1, **Save Version → Save & Run All** | `MODE='train'`, `SESSION=1`, `MAX_HOURS=11.0` | ~11.5 h |
| Day 1 night: session 2, after adding session 1's output as input | `SESSION=2`, `MAX_HOURS=9.0`, `EVALUATE=True` | ~10.5 h |
| Day 2: collect results, write up | | |

Total is about 22 GPU-session hours per person. Stop the interactive session after the smoke test,
otherwise it keeps using quota.

## After the smoke test, check

- Two GPUs: the log says `2 x cuda`.
- Loss falls and stays finite.
- `this session should reach ~step N` is not meaningful in a 600-step smoke test; compute
  `steps per hour = it/s × 3600` yourself.
- The evaluation prints an FID (the value is meaningless at this point; it only shows that it runs).

## Output

`/kaggle/working/runs/<run>/`

| File | Use |
|---|---|
| `latest.pt` | resume training, and sampling (EMA weights inside) |
| `ema_XXXXXXX.pt` | snapshots for comparing steps |
| `samples/step_*.png` | 64 images from fixed noise every 5k steps |
| `log.csv`, `loss.png` | loss curve |

`/kaggle/working/report/metrics_*.json` holds FID (and Inception Score for CIFAR-10).

## Reading the results

- Judge progress by the sample grids and FID. The loss flattens early while samples keep improving.
- FID here uses 10k generated images and DDIM with 100 steps. The paper uses 50k images and 1000
  steps, so **these numbers are not directly comparable to the paper's 3.17**.

## If something goes wrong

| Problem | Fix |
|---|---|
| `no checkpoint for '<run>'` | session 1's output is not attached as input |
| `checkpoint config differs` | the preset changed between sessions; keep the same commit |
| out of memory | add `--batch-size` (half) to the train command and keep it for all sessions |
| `loss is nan` | the last good `latest.pt` is kept; resume from it, report the step |

## Optional: a Mac as an extra worker

Apple-silicon GPUs work through PyTorch `mps` (no `torchrun`):

```bash
python run.py --run mnist --stage prepare
caffeinate -i python run.py --run mnist --stage train --max-hours 8
```

Measured on an M5 (32 GB), short benchmark: CIFAR-10 model ~97 images/s, CelebA-64 model ~28
images/s in full precision (what `run.py` uses on a Mac). Sustained speed may be lower.

## Pausing and resuming the Modal CIFAR-10 run

Run `cifar10` (paper-size 35.7M model, batch 256, one L40S) was **stopped on 2026-12-12 at step 61,646**
(training time used: about 2.7 of 7.5 hours). Checkpoints are on the Modal volume `ddpm-runs`
(`cifar10/latest.pt`, `cifar10/ema_0025000.pt`, `cifar10/ema_0050000.pt`).

Intermediate FID (10k samples, DDIM 50 steps, against the 50k training images):
step 25k: 15.60, step 50k: 12.46.

Resume with the remaining budget (a fresh time limit starts from the moment you launch):

```bash
DDPM_GPU=L40S modal run --detach modal_train.py::main --resume --hours 4.7
modal app logs ddpm                         # progress and GPU utilisation
modal run --detach modal_train.py::eval_snapshots --steps 100000   # FID of a snapshot
```

A checkpoint is written every 30 minutes and every 25k steps, so a stop loses at most 30 minutes.

## Results so far

See `reports/README.md`. CIFAR-10 (paper setting) reached FID 8.35 (50k samples) after 100k steps.
