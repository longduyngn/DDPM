# Denoising Diffusion Probabilistic Models (DDPM & DDIM) — PyTorch Reproduction & Generative Baselines

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-%3E%3D2.4-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![TorchVision](https://img.shields.io/badge/TorchVision-0.19%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/vision/)
[![torch-fidelity](https://img.shields.io/badge/Metrics-torch--fidelity-4B8BBE)](https://github.com/toshas/torch-fidelity)
[![Hugging Face Datasets](https://img.shields.io/badge/Datasets-HuggingFace-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/docs/datasets/)
[![Modal](https://img.shields.io/badge/Cloud%20GPUs-Modal-00D26A)](https://modal.com/)
[![Matplotlib](https://img.shields.io/badge/Visualization-Matplotlib-11557C)](https://matplotlib.org/)
[![LaTeX Report](https://img.shields.io/badge/Report-LaTeX%20%2F%20BibTeX-008080?logo=latex&logoColor=white)](reports/main.tex)

Official PyTorch reproduction and comparative study for **IT3320E (Intro to Deep Learning)** at **Hanoi University of Science and Technology (HUST)**.

This repository implements **Denoising Diffusion Probabilistic Models (DDPM)** and **Denoising Diffusion Implicit Models (DDIM)** from scratch, evaluates **linear vs. cosine** noise schedules across five image benchmarks (**MNIST**, **Fashion-MNIST**, **CIFAR-10**, **CelebA-64**, **LSUN Bedroom-64**), and conducts controlled comparisons against a **Convolutional VAE** on MNIST and **SNGAN-ResNet** / **DCGAN** baselines on CIFAR-10 under matched data budgets and unified `torch-fidelity` evaluation.

---

## 1. Reproduced Papers & References

| Topic | Paper | Venue | Link | Local PDF |
|---|---|---|---|---|
| **DDPM** | Ho, Jain, Abbeel — *Denoising Diffusion Probabilistic Models* | NeurIPS 2020 | [arXiv:2006.11239](https://arxiv.org/abs/2006.11239) | [`papers/DDPM.pdf`](papers/DDPM.pdf) |
| **DDIM & SLERP / ODE** | Song, Meng, Ermon — *Denoising Diffusion Implicit Models* | ICLR 2021 | [arXiv:2010.02502](https://arxiv.org/abs/2010.02502) | [`papers/DDIM.pdf`](papers/DDIM.pdf) |
| **Cosine Schedule** | Nichol & Dhariwal — *Improved Denoising Diffusion Probabilistic Models* | ICML 2021 | [arXiv:2102.09672](https://arxiv.org/abs/2102.09672) | [`papers/Improved_DDPM.pdf`](papers/Improved_DDPM.pdf) |
| **Probability Flow ODE** | Song et al. — *Score-Based Generative Modeling through SDEs* | ICLR 2021 | [arXiv:2011.13456](https://arxiv.org/abs/2011.13456) | — |
| **VAE** | Kingma & Welling — *Auto-Encoding Variational Bayes* | ICLR 2014 | [arXiv:1312.6114](https://arxiv.org/abs/1312.6114) | — |
| **$\beta$-VAE** | Higgins et al. — *$\beta$-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework* | ICLR 2017 | — | — |
| **GAN** | Goodfellow et al. — *Generative Adversarial Nets* | NeurIPS 2014 | [arXiv:1406.2661](https://arxiv.org/abs/1406.2661) | [`papers/GAN.pdf`](papers/GAN.pdf) |
| **DCGAN** | Radford, Metz, Chintala — *Unsupervised Representation Learning with Deep Convolutional GANs* | ICLR 2016 | [arXiv:1511.06434](https://arxiv.org/abs/1511.06434) | [`papers/DCGAN.pdf`](papers/DCGAN.pdf) |
| **GAN Instability Theory** | Arjovsky & Bottou — *Towards Principled Methods for Training GANs* | ICLR 2017 | [arXiv:1701.04862](https://arxiv.org/abs/1701.04862) | — |
| **SNGAN-ResNet** | Miyato et al. — *Spectral Normalization for Generative Adversarial Networks* | ICLR 2018 | [arXiv:1802.05957](https://arxiv.org/abs/1802.05957) | [`papers/SNGAN.pdf`](papers/SNGAN.pdf) |
| **SAGAN** | Zhang et al. — *Self-Attention Generative Adversarial Networks* | ICML 2019 | [arXiv:1805.08318](https://arxiv.org/abs/1805.08318) | [`papers/SAGAN.pdf`](papers/SAGAN.pdf) |
| **FID / TTUR** | Heusel et al. — *GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium* | NeurIPS 2017 | [arXiv:1706.08500](https://arxiv.org/abs/1706.08500) | — |
| **IS & Mode Collapse** | Salimans et al. — *Improved Techniques for Training GANs* | NeurIPS 2016 | [arXiv:1606.03498](https://arxiv.org/abs/1606.03498) | — |
| **KID** | Bińkowski et al. — *Demystifying MMD GANs* | ICLR 2018 | [arXiv:1801.01401](https://arxiv.org/abs/1801.01401) | — |
| **Precision & Recall** | Kynkäänniemi et al. — *Improved Precision and Recall Metric for Assessing Generative Models* | NeurIPS 2019 | [arXiv:1904.06991](https://arxiv.org/abs/1904.06991) | [`papers/Precision_Recall.pdf`](papers/Precision_Recall.pdf) |
| **Density & Coverage** | Naeem et al. — *Reliable Fidelity and Diversity Metrics for Generative Models* | ICML 2020 | [arXiv:2002.09797](https://arxiv.org/abs/2002.09797) | [`papers/Density_Coverage.pdf`](papers/Density_Coverage.pdf) |
| **$L_2$ Memorization** | Carlini et al. — *Extracting Training Data from Diffusion Models* | USENIX Sec 2023 | [arXiv:2301.13188](https://arxiv.org/abs/2301.13188) | — |

---

## 2. Features & Implementation Highlights

- **Paper-Faithful PixelCNN++ U-Net (`src/network.py`, `src/modules.py`):** `GroupNorm(32)`, `SiLU`, single-head `scaled_dot_product_attention` at `16x16` + bottleneck, sinusoidal timestep embeddings (`half - 1` scaling), and zero-initialized residual projections (`8.95M` for `32x32` grayscale, `35.75M` for CIFAR-10, `78.70M` for CelebA-64, `71.44M` for Bedroom-64, `113.67M` for `256x256`).
- **Schedules, Samplers & Exact Likelihood (`src/diffusion.py`):**
  - **Linear** ($\beta_1=10^{-4} \to \beta_T=0.02$) and **Cosine** ($s=0.008$, $\beta_t \le 0.999$) schedules over $T=1000$.
  - **DDPM** ancestral sampling ($\sigma_t^2 = \beta_t$) and **DDIM** deterministic/stochastic sub-sequence sampling (`linear`, `quad`, and Improved DDPM constant-striding for cosine; $\eta \ge 0$ and $\hat{\sigma}_t$).
  - Discretized Gaussian **VLB NLL** (`bits/dim`), **Rate-Distortion** curves (`bits/dim` vs. `RMSE [0, 255]`), **DDIM ODE inversion/reconstruction MSE** (`[0, 1]`), and **SLERP** line/2D grids.
- **Fair GAN & VAE Baselines (`src/gan.py`, `VAE-MNIST/`):**
  - **Baseline 1 (`*_sngan`):** Miyato et al. (2018) SNGAN-ResNet (`G=4.28M`, `D=1.05M` on CIFAR-10; Spectral Normalization on $D$, no BatchNorm in $D$, Hinge loss, `n_dis=5`, optional SAGAN self-attention).
  - **Baseline 3 (`*_dcgan`):** Radford et al. (2016) DCGAN (`G=3.68M`, `D=0.66M` on CIFAR-10; BatchNorm in both $G$ and $D$, non-saturating BCE, `n_dis=1`).
  - **MNIST VAE (`VAE-MNIST/`):** Convolutional VAE (`0.200M` params, `EMBEDDING_DIM=2`, `500 * mean_BCE + KL`) on identical $32\times 32$ zero-padded MNIST.
- **Mode Collapse & Memorization Diagnostics (`src/metrics.py`, `src/eval.py`, `tools/eval_memorization.py`):**
  - `torch-fidelity` **FID**, **IS**, **KID**, **Precision / Recall**, plus **Density / Coverage ($k=5$)**, **$K$-means mode coverage / entropy / KL ($K \in \{20, 100\}$)**, pairwise feature diversity ratio, and **pixel + Inception-v3 $L_2$ 1-NN / $d_1/d_2$ memorization audits** calibrated against held-out test sets.
- **Production Cloud & Multi-GPU Infrastructure (`run.py`, `modal_train.py`, `notebook/`):**
  - Distributed Data Parallel (`torchrun`), `bfloat16` / `float16` AMP, `torch.compile`, `ema_decay=0.9999` warm-up, atomic `.tmp` checkpointing, memory-mapped `.npy` + GPU VRAM preloading, and time-budgeted resume across **Modal**, **Kaggle T4x2**, and **Google Colab**.

---

## 3. Repository Structure

```text
DDPM/
├── run.py                          # Single CLI entrypoint (prepare -> train -> sample -> eval | all)
├── modal_train.py                  # Modal cloud runner (::main for train/eval, ::compare for L2 NN)
├── modal_memorization.py           # Post-hoc Modal evaluation & L2 memorization audit for 32x32 runs
├── requirements.txt                # Core dependencies (torch>=2.4, torchvision, torch-fidelity, datasets...)
├── TRAINING.md                     # Operational runbook for Kaggle / Modal / Mac MPS
│
├── src/
│   ├── config.py                   # Frozen Config dataclass & presets (DDPM linear/cosine + SNGAN/DCGAN)
│   ├── modules.py                  # ResBlock, Attention (SDPA), SinusoidalTimeEmb
│   ├── network.py                  # PixelCNN++-style multi-scale UNet
│   ├── diffusion.py                # Schedules, L_simple, DDPM/DDIM samplers, SLERP, VLB/RD, ODE recon
│   ├── gan.py                      # SNGAN-ResNet & DCGAN architectures, Hinge/BCE losses, GAN SLERP
│   ├── data.py                     # Auto-download (torchvision + Hugging Face), StyleGAN crop, mmap cache
│   ├── eval.py                     # Distributed sampling, FID/IS/KID/PR, Density/Coverage, DDIM sweep
│   ├── metrics.py                  # Mode-collapse diagnostics & pixel/feature L2 NN memorization
│   └── utils.py                    # Atomic checkpoints, EMA warm-up, legacy_ckpt compatibility
│
├── tools/
│   ├── make_figures.py             # Generates loss, FID, IS, Precision/Recall/Coverage, RD & sweep plots
│   ├── eval_memorization.py        # Unified cross-model evaluation (DDPM, SNGAN, DCGAN, VAE dirs)
│   ├── memorization.py             # Standalone pixel & Inception-feature L2 memorization audit
│   ├── compare_runs.py             # Multi-run FID-vs-step comparison plots
│   └── make_kaggle_kernel.py       # Notebook/kernel sync helper
│
├── notebook/
│   ├── DDPM.ipynb                  # Original MNIST prototype notebook
│   ├── kaggle/kaggle_train.ipynb   # Kaggle T4x2 runner (DDPM + GAN baselines, resume & eval)
│   └── colab/colab_train.ipynb     # Google Colab GPU runner
│
├── VAE-MNIST/                      # Convolutional VAE baseline on 32x32 padded MNIST
│   ├── train.py / test.py          # Training loop & latent/reconstruction visualization
│   ├── pyimagesearch/              # config.py, network.py (Encoder/Decoder/VAE), utils.py
│   └── output/                     # Saved training plots, 2D latent manifold grids & random samples
│
├── papers/                         # Reference PDFs (DDPM, DDIM, Improved DDPM, GAN, DCGAN, SNGAN, ...)
│
└── reports/                        # Full LaTeX report & archived experiment outputs
    ├── main.tex / references.bib   # Complete IT3320E project report & external BibTeX database
    ├── README.md                   # Detailed evaluation notes & extra audit summaries
    ├── BEYOND_THE_PAPER.md         # Exact inventory of non-paper engineering & methodological additions
    ├── cifar10_gan_comparison.md   # Quick summary table (DCGAN vs DDPM linear/cosine)
    ├── figures/                    # All figures included in main.tex (43 generated/archived PNGs)
    ├── mnist/ & fashion_mnist/     # Grayscale 32x32 DDPM logs, metrics, grids & memorization audits
    ├── cifar10/ & cifar10_cosine/  # CIFAR-10 DDPM linear & cosine results (100k steps, 25.6M images)
    ├── cifar10_sngan/              # Baseline 1 SNGAN-ResNet results (40k G-steps x n_dis=5 = 25.6M imgs)
    ├── cifar10_dcgan/              # Baseline 3 DCGAN results (200k steps x n_dis=1 = 25.6M imgs)
    └── celeba64*/, bedroom64*/     # 64x64 linear vs cosine results (200k steps)
```

---

## 4. Key Experimental Results

### 4.1 DDPM & DDIM Benchmarks Across Five Datasets (DDIM, 100 steps, $\eta = 0.0$)

| Run | Step | Params | Train FID $\downarrow$ | Test FID $\downarrow$ | IS $\uparrow$ | VLB (bpd) $\downarrow$ | Recon MSE $\downarrow$ | RD RMSE $\downarrow$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `mnist` | 30k | 8.95M | 2.31 | 2.92 | — | 1.377 | 0.000794 | 0.402 |
| `fashion_mnist` | 40k | 8.95M | 3.05 | 3.99 | — | 2.582 | 0.007636 | 0.740 |
| `cifar10` (linear) | 100k | 35.75M | 8.35 | 10.38 | 8.42 ± 0.07 | 3.846 | **0.001533** | 0.951 |
| `cifar10_cosine` | 100k | 35.75M | **5.74** | **7.79** | **8.90 ± 0.14** | **3.661** | 0.002744 | **0.648** |
| `celeba64` (linear) | 200k | 78.70M | 6.98 | **7.51** | — | 3.644 | **0.000428** | 0.972 |
| `celeba64_cosine` | 200k | 78.70M | **4.61** | 7.71 | — | **3.507** | 0.001699 | **0.673** |
| `bedroom64` (linear) | 200k | 71.44M | **5.32** | **7.94** | — | 3.468 | **0.000812** | 0.908 |
| `bedroom64_cosine` | 200k | 71.44M | 9.38 | 12.25 | — | **3.216** | 0.002385 | **0.615** |

*(Note: `cifar10_cosine` shows the updated `report/gan_setting/` 50k evaluation with Improved DDPM constant-striding and `clip_denoised=True`; the pre-fix 50k run yielded FID `7.33` and IS `8.93 ± 0.13`.)*

### 4.2 Equal-Budget CIFAR-10 Comparison: DDPM vs. SNGAN-ResNet vs. DCGAN (25.6M Real Images)

Evaluated with 50,000 generated samples against identical 50,000 train / 10,000 test splits in `torch-fidelity` and 5,000 samples for $L_2$ 1-NN memorization:

| Model | Params | NFE | img/s $\uparrow$ | Train FID $\downarrow$ | IS $\uparrow$ | Prec $\uparrow$ | Recall $\uparrow$ | Cov ($k=5$) $\uparrow$ | Mode KL$_{100}$ $\downarrow$ | Feat $\bar{d}_1$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cifar10_cosine` | 35.75M | 100 | 26.4 | **5.74** | **8.90** | 0.660 | **0.589** | **0.875** | **0.065** | 12.45 |
| `cifar10` (linear) | 35.75M | 100 | 26.4 | 8.35 | 8.41 | 0.655 | 0.556 | 0.828 | 0.108 | 12.58 |
| `cifar10_sngan` | 4.28M / 1.05M | 1 | 1512.9 | 15.35 | 8.08 | 0.741 | 0.340 | 0.646 | 0.295 | 13.44 |
| `cifar10_dcgan` | 3.68M / 0.66M | 1 | **3311.9** | 24.83 | 7.11 | **0.807** | 0.151 | 0.443 | 0.492 | 14.00 |

<p align="center">
  <img src="reports/figures/cifar10_gan_vs_ddpm_compare.png" width="95%" alt="CIFAR-10 DDPM vs SNGAN vs DCGAN comparison"/>
</p>

- **Mode Collapse Signature:** DCGAN attains the highest Precision (`0.807`) and $125.6\times$ faster sampling, yet collapses in Recall (`0.151`) as $\mathcal{L}_D \to 0.17$ and $\mathcal{L}_G \to 4.36$. Spectral Normalization + Hinge loss + $n_{\text{dis}}=5$ in SNGAN maintains equilibrium ($\mathcal{L}_D \approx 1.32$, $\mathcal{L}_G \approx 0.54$), doubles Recall (`0.340`), and cuts FID by `9.5` points while remaining $57.4\times$ faster than 100-step DDIM. Neither GAN nor DDPM memorizes training data (`ratio < 0.7` is $\le 0.04\%$ in pixels and $0.00\%$ in Inception features).

### 4.3 MNIST Bottleneck Comparison: Convolutional VAE vs. DDPM (10k Samples vs. 60k Train)

| Model | Params | Latent Dim | Pixel $\bar{d}_1$ | Pixel $\Delta_{\text{test-gen}}$ | Inception Feat $\bar{d}_1$ | Feat $\Delta_{\text{test-gen}}$ | Feat $r < 0.7$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `real_test` (10k) | — | — | 8.44 | 0.00 | 6.55 | 0.00 | 0.02% |
| `mnist` DDPM (30k) | 8.95M | $32\times 32$ (1024) | 8.88 | $-0.45$ | **6.79** | **$-0.24$** | 0.01% |
| `VAE-MNIST` (100 ep) | 0.200M | 2 | 9.16 | $-0.72$ | 11.05 | $-4.50$ | 0.00% |

---

## 5. Quick Start & Reproduction

### 5.1 Installation
```bash
git clone https://github.com/longduyngn/DDPM.git
cd DDPM
pip install -r requirements.txt
```

### 5.2 Local / Multi-GPU Training & Evaluation (`run.py`)
```bash
# End-to-end (prepare -> train -> sample + SLERP -> FID, IS, KID, PR, NLL, recon MSE, L2 NN)
python run.py --run cifar10
python run.py --run cifar10_sngan
python run.py --run cifar10_dcgan

# Multi-GPU DDP
torchrun --standalone --nproc_per_node=2 run.py --run cifar10_sngan

# Evaluate an existing checkpoint or sweep DDIM (steps x eta)
python run.py --run cifar10 --stage eval --ckpt runs/cifar10/latest.pt --ddim-sweep
python run.py --run cifar10_sngan --stage sample --ckpt runs/cifar10_sngan/latest.pt

# Unified cross-model memorization & mode-coverage comparison
python tools/eval_memorization.py --dataset cifar10 --runs cifar10 cifar10_cosine cifar10_sngan cifar10_dcgan
```

### 5.3 Modal Cloud Runners (`modal_train.py`)
```bash
# Launch detached training + automatic curve/final eval + figure plotting
modal run --detach modal_train.py::main --run cifar10
modal run --detach modal_train.py::main --run cifar10_sngan
modal run --detach modal_train.py::main --run cifar10_dcgan

# Resume after interruption or switch GPU tier (e.g., L40S)
DDPM_GPU=L40S modal run --detach modal_train.py::main --run cifar10_sngan --resume --hours 4

# Cross-model CIFAR-10 memorization comparison on Modal volume `ddpm-runs`
modal run modal_train.py::compare --runs cifar10,cifar10_cosine,cifar10_sngan,cifar10_dcgan
```

### 5.4 Kaggle / Colab & VAE-MNIST
- **Notebooks:** Open [`notebook/kaggle/kaggle_train.ipynb`](notebook/kaggle/kaggle_train.ipynb) (`GPU T4 x2`) or [`notebook/colab/colab_train.ipynb`](notebook/colab/colab_train.ipynb) and edit only the top configuration cell (`RUN`, `MODE`, `SESSION`).
- **MNIST VAE:**
  ```bash
  cd VAE-MNIST
  python train.py
  python test.py
  ```
- **Compile LaTeX Report:**
  ```bash
  cd reports
  pdflatex main && bibtex main && pdflatex main && pdflatex main
  ```

---

## 6. Report & BibTeX

Full derivations, proofs (DDIM Lemma 1, Theorem 1, Proposition 1), architectural breakdowns, and theoretical/empirical analyses of VAE blurring and GAN mode collapse are documented in [`reports/main.tex`](reports/main.tex) with references managed in [`reports/references.bib`](reports/references.bib).
