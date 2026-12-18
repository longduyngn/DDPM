"""CelebA-64 live diffusion inference engine reusing src/ models and schedules."""
import base64
import io
import os
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision.utils import make_grid

from src.diffusion import Diffusion, slerp
from src.utils import load_ema_model


REPO_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = REPO_ROOT / 'reports'


def _tensor_to_png_b64(tensor: torch.Tensor, nrow: int = 2, scale: float = 1.0) -> str:
    """Convert BCHW tensor into a base64 PNG string with continuous [-1, 1] mapping."""
    img = tensor.detach().cpu().float()
    if scale != 1.0:
        img = img / scale
    img = (img.clamp(-1.0, 1.0) + 1.0) * 0.5
    if img.shape[0] > 1:
        grid = make_grid(img, nrow=nrow, padding=2, pad_value=0.08)
    else:
        grid = img[0]
    arr = (grid.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode('ascii')


def list_celeba64_checkpoints():
    """Discover all CelebA-64 .pt checkpoints under reports/celeba64*."""
    found = []
    if not REPORTS_DIR.exists():
        return found
    for run_dir in sorted(REPORTS_DIR.glob('celeba64*')):
        if not run_dir.is_dir():
            continue
        for pt in sorted(run_dir.glob('*.pt')):
            rel = pt.relative_to(REPO_ROOT).as_posix()
            size_mb = round(pt.stat().st_size / (1024 * 1024), 1)
            found.append({
                'id': rel,
                'run': run_dir.name,
                'file': pt.name,
                'size_mb': size_mb,
                'is_ema_only': pt.name.startswith('ema_'),
            })
    # Prefer ema_0200000.pt (or highest ema_*.pt) first as default
    found.sort(key=lambda c: (not c['is_ema_only'], c['run'], c['file']), reverse=False)
    ema_items = [c for c in found if c['is_ema_only']]
    if ema_items:
        best = max(ema_items, key=lambda c: c['file'])
        found.remove(best)
        found.insert(0, best)
    return found


class ModelManager:
    """Thread-safe lazy loader & cache for CelebA-64 EMA checkpoints."""

    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self._lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._ckpt_id = None
        self._model = None
        self._cfg = None
        self._step = None
        self._diffusion = None

    def get(self, ckpt_id: str | None = None):
        ckpts = list_celeba64_checkpoints()
        if not ckpts:
            raise FileNotFoundError('No CelebA-64 checkpoints (.pt) found in reports/celeba64*.')
        target_id = ckpt_id or ckpts[0]['id']
        target_path = (REPO_ROOT / target_id).resolve()
        if not str(target_path).startswith(str(REPORTS_DIR.resolve())) or not target_path.exists():
            raise FileNotFoundError(f'Checkpoint not found: {target_id}')

        with self._lock:
            if self._ckpt_id != target_id:
                model, cfg, step = load_ema_model(str(target_path), self.device)
                self._model = model
                self._cfg = cfg
                self._step = int(step)
                self._diffusion = Diffusion(cfg, self.device)
                self._ckpt_id = target_id
            return self._model, self._cfg, self._step, self._diffusion, self._ckpt_id

    @property
    def infer_lock(self):
        return self._infer_lock


MANAGER = ModelManager()


@torch.no_grad()
def stream_sampling(
    ckpt_id: str | None,
    sampler: str = 'ddim',
    steps: int = 50,
    eta: float = 0.0,
    spacing: str = 'linear',
    seed: int = 42,
    batch_size: int = 1,
    cancel_event: threading.Event | None = None,
):
    """Yield per-step denoising telemetry and PNG frames (x_t and x0_hat)."""
    model, cfg, ckpt_step, diffusion, active_ckpt = MANAGER.get(ckpt_id)
    device = MANAGER.device
    batch_size = max(1, min(int(batch_size), 4))
    nrow = 2 if batch_size > 1 else 1
    gen = torch.Generator(device='cpu').manual_seed(int(seed))

    def randn():
        return torch.randn((batch_size, cfg.channels, cfg.image_size, cfg.image_size), generator=gen).to(device)

    x = randn()
    if sampler == 'ddpm':
        seq = list(range(diffusion.timesteps - 1, -1, -1))
    else:
        seq = diffusion._timestep_sequence(int(steps), spacing)

    clip_denoised = (sampler == 'ddpm' or diffusion.schedule == 'cosine' or diffusion.legacy)
    one = torch.ones((), device=device)
    total = len(seq)
    t_start = time.perf_counter()

    yield {
        'type': 'meta',
        'ckpt': active_ckpt,
        'ckpt_step': ckpt_step,
        'schedule': diffusion.schedule,
        'sampler': sampler,
        'total_steps': total,
        'device': device.type,
        'image_size': cfg.image_size,
        'xt_b64': _tensor_to_png_b64(x, nrow=nrow),
    }

    # For 1000-step DDPM on CPU, stream every 10th step (plus first 5 and final step) to keep SSE responsive
    emit_stride = 10 if (sampler == 'ddpm' and total > 200) else 1

    for i, t in enumerate(seq):
        if cancel_event is not None and cancel_event.is_set():
            yield {'type': 'cancelled', 'step': i, 'total_steps': total}
            return

        a_bar = diffusion.alpha_bar[t]
        a_bar_prev = diffusion.alpha_bar[seq[i + 1]] if i + 1 < total else one
        x0_hat, eps = diffusion._predict(model, x, t, a_bar, clip_denoised=clip_denoised)

        if sampler == 'ddpm':
            beta, alpha = diffusion.betas[t], diffusion.alphas[t]
            x = (a_bar_prev.sqrt() * beta / (1.0 - a_bar)) * x0_hat \
                + (alpha.sqrt() * (1.0 - a_bar_prev) / (1.0 - a_bar)) * x
            if t > 0:
                x = x + beta.sqrt() * randn()
        else:
            sigma_eta = float(eta) * ((1.0 - a_bar_prev) / (1.0 - a_bar) * (1.0 - a_bar / a_bar_prev)).sqrt()
            x = a_bar_prev.sqrt() * x0_hat + (1.0 - a_bar_prev - sigma_eta ** 2).clamp(min=0.0).sqrt() * eps
            if i + 1 < total and float(eta) > 0.0:
                x = x + sigma_eta * randn()

        step_num = i + 1
        if step_num % emit_stride == 0 or step_num <= 3 or step_num == total:
            a_val = float(a_bar_prev.item())
            snr = a_val / max(1.0 - a_val, 1e-8)
            elapsed = time.perf_counter() - t_start
            yield {
                'type': 'step',
                'step': step_num,
                'total_steps': total,
                't': int(t),
                'alpha_bar': round(a_val, 6),
                'snr': round(min(snr, 9999.0), 4),
                'elapsed_s': round(elapsed, 2),
                'nfe_per_s': round(step_num / max(elapsed, 1e-6), 2),
                'xt_b64': _tensor_to_png_b64(x, nrow=nrow),
                'x0_hat_b64': _tensor_to_png_b64(x0_hat, nrow=nrow),
            }

    yield {
        'type': 'done',
        'elapsed_s': round(time.perf_counter() - t_start, 2),
        'final_b64': _tensor_to_png_b64(x, nrow=nrow),
    }


@torch.no_grad()
def stream_slerp(
    ckpt_id: str | None,
    seed_a: int = 11,
    seed_b: int = 77,
    n_frames: int = 6,
    steps: int = 25,
    spacing: str = 'linear',
    cancel_event: threading.Event | None = None,
):
    """Stream DDIM (eta=0) decoding across SLERP interpolations between two noise seeds."""
    model, cfg, ckpt_step, diffusion, active_ckpt = MANAGER.get(ckpt_id)
    device = MANAGER.device
    n_frames = max(3, min(int(n_frames), 9))

    g_a = torch.Generator(device='cpu').manual_seed(int(seed_a))
    g_b = torch.Generator(device='cpu').manual_seed(int(seed_b))
    shape = (1, cfg.channels, cfg.image_size, cfg.image_size)
    z0 = torch.randn(shape, generator=g_a).to(device)
    z1 = torch.randn(shape, generator=g_b).to(device)
    alphas = torch.linspace(0.0, 1.0, n_frames, device=device)
    x = torch.cat([slerp(z0, z1, a) for a in alphas], dim=0)

    seq = diffusion._timestep_sequence(int(steps), spacing)
    clip_denoised = (diffusion.schedule == 'cosine' or diffusion.legacy)
    one = torch.ones((), device=device)
    total = len(seq)
    t_start = time.perf_counter()

    yield {
        'type': 'meta',
        'ckpt': active_ckpt,
        'ckpt_step': ckpt_step,
        'total_steps': total,
        'n_frames': n_frames,
    }

    for i, t in enumerate(seq):
        if cancel_event is not None and cancel_event.is_set():
            yield {'type': 'cancelled', 'step': i, 'total_steps': total}
            return
        a_bar = diffusion.alpha_bar[t]
        a_bar_prev = diffusion.alpha_bar[seq[i + 1]] if i + 1 < total else one
        x0_hat, eps = diffusion._predict(model, x, t, a_bar, clip_denoised=clip_denoised)
        x = a_bar_prev.sqrt() * x0_hat + (1.0 - a_bar_prev).clamp(min=0.0).sqrt() * eps

        step_num = i + 1
        elapsed = time.perf_counter() - t_start
        yield {
            'type': 'step',
            'step': step_num,
            'total_steps': total,
            't': int(t),
            'elapsed_s': round(elapsed, 2),
            'strip_b64': _tensor_to_png_b64(x0_hat, nrow=n_frames),
        }

    # Also return individual frame PNGs at completion for crisp labeling
    frames_b64 = [_tensor_to_png_b64(x[k:k + 1], nrow=1) for k in range(n_frames)]
    yield {
        'type': 'done',
        'elapsed_s': round(time.perf_counter() - t_start, 2),
        'strip_b64': _tensor_to_png_b64(x, nrow=n_frames),
        'frames_b64': frames_b64,
        'alphas': [round(float(a.item()), 2) for a in alphas],
    }


def _decode_image_bytes(image_bytes: bytes, image_size: int, device: torch.device) -> torch.Tensor:
    """Center-crop and resize an uploaded image to (1, 3, image_size, image_size) in [-1, 1]."""
    with Image.open(io.BytesIO(image_bytes)) as im:
        im = im.convert('RGB')
        w, h = im.size
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        im = im.crop((left, top, left + side, top + side))
        im = im.resize((image_size, image_size), Image.Resampling.LANCZOS)
        arr = np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 127.5 - 1.0
    return torch.from_numpy(arr).unsqueeze(0).to(device)


@torch.no_grad()
def stream_ode_reconstruction(
    ckpt_id: str | None,
    steps: int = 30,
    spacing: str = 'linear',
    seed: int = 123,
    image_bytes: bytes | None = None,
    cancel_event: threading.Event | None = None,
):
    """Stream reversed DDIM ODE inversion (x0 -> xT) then forward DDIM decoding (xT -> x0_hat)."""
    model, cfg, ckpt_step, diffusion, active_ckpt = MANAGER.get(ckpt_id)
    device = MANAGER.device
    steps = max(5, min(int(steps), 100))

    if image_bytes is not None:
        x0 = _decode_image_bytes(image_bytes, cfg.image_size, device)
        source_label = 'Uploaded Image (Center-Cropped 64x64)'
    else:
        # Synthesize a crisp reference CelebA-64 face deterministically first so demo works out-of-the-box
        gen = torch.Generator(device='cpu').manual_seed(int(seed))
        z_ref = torch.randn((1, cfg.channels, cfg.image_size, cfg.image_size), generator=gen).to(device)
        x0 = diffusion.sample(model, z_ref.shape, sampler='ddim', steps=steps, eta=0.0,
                              spacing=spacing, x_T=z_ref).clamp(-1.0, 1.0)
        source_label = f'Generated Reference (Seed {seed})'

    desc_seq = diffusion._timestep_sequence(steps, spacing)
    asc_seq = list(reversed(desc_seq))
    total_encode = max(len(asc_seq) - 1, 1)
    total_decode = len(desc_seq)
    t_start = time.perf_counter()

    yield {
        'type': 'meta',
        'ckpt': active_ckpt,
        'ckpt_step': ckpt_step,
        'source_label': source_label,
        'total_encode': total_encode,
        'total_decode': total_decode,
        'x0_b64': _tensor_to_png_b64(x0, nrow=1),
    }

    # Phase 1: Forward ODE Inversion (x0 -> x_T) using reversed DDIM ODE (Eq. 13)
    x = x0.clone()
    for i in range(total_encode):
        if cancel_event is not None and cancel_event.is_set():
            yield {'type': 'cancelled'}
            return
        t, t_next = asc_seq[i], asc_seq[i + 1]
        a_bar = diffusion.alpha_bar[t]
        a_bar_next = diffusion.alpha_bar[t_next]
        eps = diffusion._model_eps(model, x, t)
        coeff_next = ((1.0 - a_bar_next) / a_bar_next).sqrt()
        coeff_cur = ((1.0 - a_bar) / a_bar).sqrt()
        x = a_bar_next.sqrt() * (x / a_bar.sqrt() + (coeff_next - coeff_cur) * eps)

        if (i + 1) % max(1, total_encode // 15) == 0 or (i + 1) == total_encode:
            yield {
                'type': 'encode_step',
                'step': i + 1,
                'total': total_encode,
                't': int(t_next),
                'elapsed_s': round(time.perf_counter() - t_start, 2),
                'latent_b64': _tensor_to_png_b64(x, nrow=1, scale=1.0 + 0.5 * (1.0 - float(a_bar_next.item()))),
            }

    x_T_encoded = x.clone()
    latent_b64 = _tensor_to_png_b64(x_T_encoded, nrow=1, scale=1.5)

    # Phase 2: Reverse ODE Decoding (x_T -> x_hat_0)
    clip_denoised = (diffusion.schedule == 'cosine' or diffusion.legacy)
    one = torch.ones((), device=device)
    for i, t in enumerate(desc_seq):
        if cancel_event is not None and cancel_event.is_set():
            yield {'type': 'cancelled'}
            return
        a_bar = diffusion.alpha_bar[t]
        a_bar_prev = diffusion.alpha_bar[desc_seq[i + 1]] if i + 1 < total_decode else one
        x0_hat, eps = diffusion._predict(model, x, t, a_bar, clip_denoised=clip_denoised)
        x = a_bar_prev.sqrt() * x0_hat + (1.0 - a_bar_prev).clamp(min=0.0).sqrt() * eps

        if (i + 1) % max(1, total_decode // 15) == 0 or (i + 1) == total_decode:
            yield {
                'type': 'decode_step',
                'step': i + 1,
                'total': total_decode,
                't': int(t),
                'elapsed_s': round(time.perf_counter() - t_start, 2),
                'recon_b64': _tensor_to_png_b64(x0_hat, nrow=1),
            }

    x_rec_01 = (x.clamp(-1.0, 1.0) + 1.0) * 0.5
    x0_01 = (x0 + 1.0) * 0.5
    mse = F.mse_loss(x_rec_01, x0_01).item()
    psnr = 10.0 * np.log10(1.0 / max(mse, 1e-10))

    yield {
        'type': 'done',
        'elapsed_s': round(time.perf_counter() - t_start, 2),
        'x0_b64': _tensor_to_png_b64(x0, nrow=1),
        'latent_b64': latent_b64,
        'recon_b64': _tensor_to_png_b64(x, nrow=1),
        'mse': round(mse, 6),
        'psnr': round(float(psnr), 2),
    }
