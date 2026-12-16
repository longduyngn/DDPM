# DDPM Reproduction with DDIM Evaluation (PyTorch)

Paper-faithful reproduction of **Denoising Diffusion Probabilistic Models** (Ho et al., 2020) paired with **Denoising Diffusion Implicit Models** (Song et al., 2021) for fast evaluation, SLERP latent interpolation, and ODE reconstruction.

## Paper Alignment

- **Architecture**: PixelCNN++ U-Net (`GroupNorm(32)`, `SiLU`, single-head self-attention at `16x16` + bottleneck, Transformer sinusoidal embeddings with `half - 1` scaling, zero-initialized residual projections).
- **Full-Scale Presets**:
  - `cifar10` / `cifar10_cosine`: `32x32`, `base_ch=128`, `ch_mults=(1,2,2,2)` (35.7M params), `dropout=0.1`, `batch=128`, `lr=2e-4`, `800k` steps, `hflip=True`, DDIM `quad` spacing.
  - `celeba` (`celeba64`): `64x64`, `base_ch=128`, `ch_mults=(1,2,2,2,4)` (5 resolutions `64->4`), StyleGAN face crop `(25, 57, 153, 185)`, `hflip=True`, DDIM `linear` spacing.
  - `celeba_hq`: `256x256`, `base_ch=128`, `ch_mults=(1,1,2,2,4,4)` (113.7M params), `batch=64`, `lr=2e-5`, `500k` steps, `hflip=True`, DDIM `linear` spacing.
  - `bedroom` (`bedroom64`): `256x256` (or `64x64`), `hflip=False`, center-crop + Lanczos resize, `113.7M` params (`256x256`), `2.4M` steps, DDIM `linear` spacing.
- **Samplers & Metrics**:
  - **DDPM**: `T=1000` ancestral sampling with `sigma_t^2 = beta_t` and `x0` clipped to `[-1, 1]`.
  - **DDIM**: exact `floor(c*i)` (linear) and `floor(c*i^2)` (quadratic) sub-sequences, unclipped intermediate `x0`, $\eta \in \mathbb{R}_{\ge 0}$ and $\hat{\sigma}$ (`--eta hat`), plus SLERP line & 2D grid interpolations.
  - **Metrics**: 50k FID (vs train & test), Inception Score (CIFAR-10), VLB NLL (`bits/dim`), Rate-Distortion (`bits/dim` vs `RMSE [0, 255]`), DDIM ODE reconstruction MSE (`[0, 1]`), sampling wall-clock time, and optional `--ddim-sweep`.

## Structure

```
run.py                              single end-to-end entrypoint (prepare -> train -> sample -> eval)
modal_train.py                      Modal GPU runner
notebook/kaggle/kaggle_train.ipynb  Kaggle GPU runner (matches Modal paper scale)
notebook/colab/colab_train.ipynb    Google Colab GPU runner (matches Modal paper scale)
src/config.py             full-scale paper presets
src/network.py            U-Net architecture
src/modules.py            ResBlock, single-head Attention, sinusoidal time embeddings
src/diffusion.py          schedules, L_simple, DDPM/DDIM samplers, SLERP, VLB NLL, DDIM ODE recon
src/data.py               auto-download (torchvision + Hugging Face) & preprocessing
src/eval.py               FID (50k), IS, VLB NLL, DDIM recon, sweep & SLERP grids
```

## Usage

```bash
pip install -r requirements.txt

# End-to-end (prepare -> train -> sample + SLERP -> 50k FID, IS, NLL, recon MSE):
python run.py --run cifar10
torchrun --standalone --nproc_per_node=2 run.py --run cifar10

# Evaluate or sample an existing checkpoint:
python run.py --run cifar10 --stage eval --ckpt runs/cifar10/latest.pt --ddim-sweep
python run.py --run cifar10 --stage sample --ckpt runs/cifar10/latest.pt

# Modal (auto-downloads CIFAR-10, CelebA, CelebA-HQ, LSUN Bedroom):
modal run --detach modal_train.py --run cifar10
modal run --detach modal_train.py --run celeba
modal run --detach modal_train.py --run bedroom
```
