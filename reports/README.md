# Results

All numbers come from the code in this repository. Checkpoints are **not** in git (about 140 MB each, over
GitHub's limit); see "Checkpoints" below.

## CIFAR-10, linear schedule (paper setting) — `reports/cifar10/`

| | |
|---|---|
| Model | paper-size U-Net, 35.7M parameters (base 128, mults 1-2-2-2, attention at 16×16, dropout 0.1) |
| Training | 100,000 steps, batch 256 (25.6M images, about a quarter of the paper's 102M), lr 2.83e-4, EMA 0.9999, BF16, 1× L40S on Modal |
| Interruption | paused once at step 61,646 and resumed from the checkpoint; about 8 minutes of progress were redone |
| Final loss | 0.0285 |

FID against the 50k training images (Inception from `torch-fidelity`, EMA weights):

| Step | Samples | Sampler | FID | Inception Score |
|---|---|---|---|---|
| 25k | 10k | DDIM 100 | 15.06 | 7.73 |
| 50k | 10k | DDIM 100 | 11.34 | 8.10 |
| 75k | 10k | DDIM 100 | 10.47 | 8.25 |
| 100k | 10k | DDIM 100 | 10.24 | 8.37 |
| **100k** | **50k** | **DDIM 100** | **8.35** | **8.42** |

Earlier, cheaper measurements (10k samples, DDIM 50): 15.60 at 25k, 12.46 at 50k.

Reading the table:
- FID depends on the number of samples (10k gives a higher value than 50k). Compare only rows with the same sample count.
- From 75k to 100k, FID improved only 2%, so the curve is flattening. This is why the run was stopped at 100k.
- The paper reports FID 3.17 with 800k steps, 1000-step sampling and the TensorFlow Inception network. **These numbers are not directly comparable.**

Files: `log.csv`, `loss.png`, `fid_curve.png`, `samples/step_*.png` (64 images from fixed noise every 5k steps),
`report/grid_*_{ddim,ddpm}.png` (final samples, DDIM 100 steps and the full 1000-step DDPM sampler),
`report/sequence_*.png` (denoising sequence), `report/{final,curve,early}/metrics_*.json`.

## CIFAR-10: linear vs cosine noise schedule — `reports/cifar10_cosine/`

Same model, data, optimiser and training budget (100,000 steps, batch 256); only the noise schedule differs
(`linear` from the paper, `cosine` from Nichol & Dhariwal 2021). One run of each, one seed.
The cosine run was trained on a second Modal account, 1× L40S.

| Step | Samples | Linear FID | Cosine FID | Linear IS | Cosine IS |
|---|---|---|---|---|---|
| 25k | 10k | **15.06** | 20.59 | 7.73 | 8.18 |
| 50k | 10k | **11.34** | 12.47 | 8.10 | 8.63 |
| 75k | 10k | 10.47 | 10.48 | 8.25 | 8.85 |
| 100k | 10k | 10.24 | **9.32** | 8.37 | 8.76 |
| **100k** | **50k** | 8.35 | **7.33** | 8.42 | **8.93** |

All with the EMA weights and DDIM 100 steps, against the 50k training images.

![FID against step](cifar10_compare.png)

Reading it:
- Cosine learns more slowly at first (37% worse FID at 25k, 10% at 50k), catches up at 75k, and ends ahead (7.33 against 8.35 with 50k samples).
- Its curve is still falling at 100k while the linear one has flattened, so the gap could widen with longer training. We did not test that.
- With a single run per schedule, a difference of about 1 FID point is suggestive, not conclusive.
- The training losses of the two schedules (0.029 and 0.053) are not comparable: the loss depends on the schedule.
- `report/mid/` holds extra 10k-sample measurements taken during the cosine run (they repeat the 25k and 50k values).

## Fashion-MNIST — `reports/fashion_mnist/`

40,000 steps, batch 128, 9M-parameter U-Net (base 64), lr 2e-4, EMA 0.9999, 1× L4 on Modal (about 70 minutes of training).

| Step | Samples | Sampler | FID |
|---|---|---|---|
| 25k | 10k | DDIM 100 | 3.45 |
| 40k | 10k | DDIM 100 | **3.05** |

Samples are clean garments (shirts, trousers, shoes, bags) on black backgrounds; see `report/grid_*`.
As for MNIST, the Inception network was trained on photographs, so use these FID values only to compare Fashion-MNIST runs with each other.
FID was computed against the 50k training images.

## MNIST — `reports/mnist/`

30,000 steps, batch 128, 9M-parameter U-Net, 2× T4 on Kaggle (1.4 h). FID-10k 2.31 (DDIM 100).
The Inception network was trained on photographs, so this value is only useful for comparing MNIST runs with each other.

## Extra metrics for the 32×32 runs — `reports/<run>/report/extra/`

The 64×64 runs already had test FID, likelihood and reconstruction numbers. These were missing for the four
required-dataset runs, so they were computed afterwards from the saved EMA checkpoints (no training;
`modal_memorization.py`). 10k samples, DDIM 100, FID against the 50k training images, test FID against the 10k test images.

| Run (step) | Train FID-10k | Test FID-10k | IS | VLB NLL (bits/dim) | DDIM recon MSE [0,1] | Final distortion RMSE [0,255] |
|---|---|---|---|---|---|---|
| MNIST (30k) | 2.36 | 2.92 | n/a | 1.38 | 0.00079 | 0.40 |
| Fashion-MNIST (40k) | 3.06 | 3.99 | n/a | 2.58 | 0.00764 | 0.74 |
| CIFAR-10 linear (100k) | 10.25 | 12.22 | 8.37 | 3.85 | 0.00153 | 0.95 |
| CIFAR-10 cosine (100k) | 7.62 | 9.60 | 8.78 | 3.66 | 0.00274 | 0.65 |

- NLL uses 256 test images and reconstruction 512, so the third digit is noise. Rate-distortion curves are in the JSON files.
- The Train FID-10k values reproduce the earlier tables (2.31, 3.05, 10.24 at 100k). Cosine is 7.62 here against 9.32 in the table above
  because the current sampler uses the evenly strided step set of Improved DDPM (it stops before t = T-1); the older code did not.
- Test FID is 0.6-2 points above train FID in every run. With 10k real images as reference this is mostly the usual finite-sample effect, not a sign of overfitting.
- Old checkpoints are loaded in compatibility mode (`legacy_ckpt` in `src/config.py`), see `BEYOND_THE_PAPER.md`.

### DDIM steps × eta (CIFAR-10 cosine, 100k) — `reports/cifar10_cosine/ddim_sweep.png`

FID with only 5k generated images against 10k real ones, so every value is inflated compared with the tables above; read it only within this table.

| S \ eta | 0.0 | 0.5 | 1.0 | sigma-hat |
|---|---|---|---|---|
| 10 | **18.8** | 21.1 | 34.5 | 230.1 |
| 20 | **14.7** | 15.8 | 23.0 | 123.4 |
| 50 | **12.9** | 13.0 | 16.3 | 52.4 |
| 100 | 12.3 | **12.1** | 14.4 | 28.2 |

- More steps help up to about 50, then gain little (50 → 100 changes FID by about 0.5, which is within the noise of a 5k-sample FID). Sampling time is linear in S (about 18 s for 10 steps and 167 s for 100 steps per 5k images on one L40S).
- The deterministic sampler (eta = 0) is best with few steps; adding noise only pays off, if at all, at 100 steps (0.5: 12.1 against 12.3, not a real difference).
- The large-variance sigma-hat sampler fails badly with few steps and approaches the others only at 100, the same ordering as in the DDIM paper.

### Nearest-neighbour memorization — `reports/<run>/report/extra/memorization_*.json`

For each generated image we take the L2 distance `d1` to its nearest training image (and `d2` to the second nearest). Real test images
are measured the same way and give the reference for "an image the model never saw". Pixels in [-1, 1], 10k queries against the full train set; "feature" is the same
measurement in the 2048-d Inception feature space. `r = d1/d2`: values far below 1 mean a near-copy.

| Run | Space | Mean d1: DDPM | Mean d1: real test | Mean d1: VAE | Mean r: DDPM | Samples with r < 0.7 (DDPM / test) | DDPM d1 below test 5th percentile (5% expected for real data) |
|---|---|---|---|---|---|---|---|
| MNIST | pixel | 8.88 | 8.44 | 9.16 | 0.947 | 0.2% / 0.4% | 3.3% |
| MNIST | feature | 6.79 | 6.55 | 11.05 | 0.963 | 0% / 0% | 3.4% |
| Fashion-MNIST | pixel | 7.48 | 7.20 | n/a | 0.957 | 0.1% / 1.9% | 2.1% |
| Fashion-MNIST | feature | 8.51 | 8.34 | n/a | 0.967 | 0% / 0.4% | 4.1% |
| CIFAR-10 linear | pixel | 19.84 | 18.42 | n/a | 0.974 | 0% / 1.9% | 1.6% |
| CIFAR-10 linear | feature | 12.57 | 11.82 | n/a | 0.977 | 0% / 1.7% | 1.9% |
| CIFAR-10 cosine | pixel | 19.57 | 18.42 | n/a | 0.973 | 0% / 1.9% | 2.2% |
| CIFAR-10 cosine | feature | 12.45 | 11.82 | n/a | 0.977 | 0% / 1.7% | 2.3% |

Reading it:
- **No sign of copying.** No DDPM run has more samples close to a training image than real unseen images have: the fraction below the test 5th percentile is 1.6-4.1% (5% would be "like real data"), r is close to 1, and the closest pairs (`nn_strip_*` pictures) show a different object each time.
- DDPM samples are slightly *farther* from the training set than real test images (mean d1 higher by 0.2-1.4), which is what a model that does not memorise looks like; part of it is imperfect samples after 100k steps.
- **VAE (MNIST only):** its samples are the farthest from the training set (feature distance 11.05 against 6.55 for real data). That is not better generalisation: its samples are far from the data distribution as a whole (we did not compute a VAE FID here). VAE results exist for MNIST only; there is no VAE for the other two datasets and no GAN.
- Limits: one seed, pixel L2 is weak on CIFAR-10 (a shifted copy looks far away), and memorization usually appears with much longer training than our 100k steps. This shows we did not observe memorization at this budget, not that the model cannot memorise.

Figures: `nn_hist_pixel_*.png` and `nn_hist_inception_feature_*.png` (distribution of d1) and `nn_strip_*` (generated image above its nearest training image).
Code: `tools/memorization.py`.

Items in this repository that are **not** in the original DDPM paper are listed in `BEYOND_THE_PAPER.md`.

## Checkpoints

| Run | Where |
|---|---|
| CIFAR-10 linear, step 100k | Modal volume `ddpm-runs`, folder `cifar10/` (`latest.pt`, `ema_0100000.pt`, snapshots every 25k) |
| local copies | `checkpoints/` (git-ignored), and Google Drive if uploaded (see TRAINING.md) |

Sample from a checkpoint (the EMA weights are inside):

```bash
python run.py --run cifar10 --stage sample --ckpt checkpoints/cifar10_linear_100k/ema_0100000.pt --sampler ddim --steps 100
```

Figures for every run can be regenerated with `python tools/make_figures.py reports/<run> --title "..."`.

To compare runs on one plot: `python tools/compare_runs.py out.png reports/runA:label reports/runB:label`.
