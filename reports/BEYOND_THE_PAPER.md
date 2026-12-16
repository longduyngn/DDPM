# What is in this repository but not in the original DDPM paper

Reference: Ho, Jain, Abbeel, *Denoising Diffusion Probabilistic Models*, NeurIPS 2020 (the "paper").
Everything below was checked against the code (`src/`, `run.py`, `tools/`), not against memory of the paper.
"Source" says where the idea comes from, so each item can be cited properly in the report.

## 1. Taken from other papers

| Item | Source | Where | What it does and why it is here |
|---|---|---|---|
| DDIM sampler, `--steps S`, `--eta` | Song et al., *DDIM*, ICLR 2021 | `Diffusion.sample`, `_timestep_sequence` | Samples with S = 100 steps instead of the paper's 1000 (10x faster). `eta=0` is deterministic (a probability-flow ODE), `eta=1` gives DDPM-like noise, `eta='hat'` is the larger-variance variant of DDIM App. D.3. All our FID numbers use DDIM-100, the paper uses 1000-step ancestral sampling, so they are **not directly comparable** with the paper's 3.17. |
| `linear` vs `quad` step spacing | DDIM App. D.2 | `_timestep_sequence` | Which timesteps the S-step sampler visits. `quad` (more steps at small t) was used for CIFAR-10 in the DDIM paper; we use it for the linear-schedule CIFAR-10 preset. |
| Cosine noise schedule | Nichol & Dhariwal, *Improved DDPM*, ICML 2021 | `make_betas` (`s = 0.008`, `beta` clipped at 0.999) | The paper uses a linear schedule only. Cosine destroys the image more slowly, so more steps carry useful signal. It is our linear-vs-cosine ablation. |
| Constant-stride DDIM for cosine (also changes the cosine FID in `reports/README.md`: 9.32 with the old sampler, 7.62 with this one) | Improved DDPM, footnote 1 | `_timestep_sequence` | `quad` spacing is a bad match for the cosine schedule, so cosine presets use an even stride. |
| SLERP interpolation of `x_T` | DDIM App. D.5 | `slerp`, `sample_slerp_line`, `sample_slerp_grid` | Interpolates between two noise latents on the sphere (linear interpolation of Gaussians shrinks the norm), then decodes with the deterministic DDIM. Shows that the noise space is smooth. |
| DDIM ODE encoding / reconstruction MSE | DDIM Sec. 5.3 | `ddim_reconstruct_mse` | Runs the ODE forward (image -> `x_T`) and back. A small MSE means the encoding is faithful. |
| L2 nearest-neighbour memorization audit, ratio d1/d2 | Carlini et al., *Extracting Training Data from Diffusion Models*, USENIX Sec. 2023 | `tools/memorization.py` | The task asks for L2 memorization against VAE/GAN. Ratio d1/d2 < 1 by a wide margin means a sample is a near-copy of one training image. The paper has no quantitative memorization measurement. |

## 2. Things the paper has, but we run at a different size

| Item | Paper | Here | Consequence |
|---|---|---|---|
| Training length (CIFAR-10) | 800k steps, batch 128 (102M images) | 100k steps, batch 256 (25.6M images) | About a quarter of the images seen. Final FID is higher and the curves were still going down for the cosine runs. |
| Datasets | CIFAR-10, CelebA-HQ 256, LSUN 256 | MNIST, Fashion-MNIST, CIFAR-10 (required), plus CelebA-64 and LSUN Bedroom-64 | 64x64 versions train in hours. Not comparable with the paper's 256x256 numbers. |
| MNIST / Fashion-MNIST model | not in the paper | smaller U-Net (`base_ch=64`, 8.95M parameters), 28x28 zero-padded to 32x32 | Padding with black before normalisation so that the border equals the background. |
| FID | official TensorFlow Inception | `torch-fidelity` PyTorch port | A different network gives slightly different numbers. Use only for comparisons inside this repo. FID depends on sample count (10k gives a higher number than 50k), so rows are only compared at equal counts. |
| Learning rate on larger batches | 2e-4 at batch 128 | `lr = 2e-4 * sqrt(batch / 128)` (`modal_train.py`) | Square-root scaling when we used batch 256. |
| NLL (bits/dim) and rate-distortion | Table 1 and Fig. 5 | `vlb_and_rate_distortion`, estimated on 256 test images | Same definition (discretised Gaussian decoder, KL terms), but a small sample, so treat the third digit as noise. |

## 3. Training details added by us (not described in the paper)

| Item | Where | Why |
|---|---|---|
| EMA warm-up: decay = `min(0.9999, (1 + step) / (10 + step))` | `run.py` | A plain 0.9999 EMA averages roughly the last 10k steps, so with runs of 25k-100k steps it would still be dominated by the random initialisation early on. The warm-up lets the EMA follow the model at the start. |
| bf16 / fp16 mixed precision, `scaled_dot_product_attention`, optional `torch.compile` | `run.py`, `src/modules.py` | Speed and memory on 1 GPU. |
| Data-parallel training (DDP), micro-batches with gradient accumulation | `run.py` | To reach the target batch size on small GPUs (T4, L4). |
| Checkpoints written atomically, automatic resume, time budget | `src/utils.py`, `modal_train.py` | Modal/Kaggle sessions get killed. The CIFAR-10 run was paused once at step 61,646 and resumed. |
| `legacy_ckpt` compatibility mode | `src/config.py`, `src/modules.py`, `src/diffusion.py` | The time embedding was changed from `freqs / half` to `freqs / (half - 1)` (and the linear-schedule DDIM stopped clipping x0) after the MNIST, Fashion-MNIST and CIFAR-10 checkpoints were trained. Loading them with the new formula silently lowers quality (FID-10k on CIFAR-10 went from 10.2 to 38.2). A checkpoint whose saved config has no DDIM fields is therefore loaded with the old embedding and old clipping. Without it the numbers below would be wrong. |
| Test-set FID with 5k real test images (64x64 runs) | `src/eval.py` | A train-vs-test check. A 5k reference makes FID larger by itself (finite-sample bias), so the train/test gap must be read with that in mind. |

## 4. A finding specific to this code (not from any paper)

`Diffusion.sample` turns `clip_denoised` on automatically for the cosine schedule (the DDPM sampler always clips),
but the forward pass of `ddim_reconstruct_mse` runs the ODE **without** clipping, and only the decoding half is
clipped. Encoder and decoder therefore do not invert each other exactly for cosine, which is the likely reason why
the cosine runs have a 3-4x higher reconstruction MSE than the linear ones (CelebA-64: 0.00170 vs 0.00043;
Bedroom-64: 0.00239 vs 0.00081). It is a hypothesis from reading the code, not tested by switching the flag, and the CIFAR-10 numbers only partly support it: in `legacy_ckpt` mode the linear model is decoded with clipping too, yet cosine is still higher there (0.00274 vs 0.00153), so clipping cannot be the whole explanation.

## 5. What we did **not** do

- No GAN was trained, so there is no GAN column; the comparison is DDPM vs VAE (the team's VAE is MNIST only).
- No learned reverse variance (Improved DDPM's hybrid loss), no classifier-free guidance, no 256x256 runs.
- Training budgets are far below the paper's, see section 2.
