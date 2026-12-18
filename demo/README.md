# CelebA-64 Diffusion Live Web Demo

Interactive FastAPI + SSE web demo visualizing CelebA-64 (`64x64`) image generation using the repository's trained EMA checkpoints in `reports/celeba64*/`.

## Features

1. **Live Denoising ($x_T \to x_0$):** Streams every DDIM / DDPM denoising step in real time, displaying both the noisy state $x_t$ and the one-step clean prediction $\hat{x}_0(x_t, t)$, live $\bar{\alpha}_t$ / $\text{SNR}(t)$ telemetry, and an interactive timeline replay scrubber.
2. **SLERP Interpolation:** Spherical linear interpolation between two Gaussian noise seeds decoded deterministically via DDIM ($\eta = 0.0$).
3. **ODE Reconstruction ($x_0 \leftrightarrow x_T$):** Reversed DDIM Probability Flow ODE inversion ($x_0 \to x_T$) followed by forward decoding ($x_T \to \hat{x}_0$), reporting exact pixel-space reconstruction MSE on $[0, 1]$ and PSNR.

## Run

From the repository root (`DDPM/`):

```powershell
python demo/app.py
```

The server binds to `http://127.0.0.1:8000` (automatically falling back to the next free port if `8000` is occupied) and opens the web UI in your browser automatically. Pass `--no-browser` to disable auto-opening.
