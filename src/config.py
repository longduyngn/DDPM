"""Run presets. One preset = one paper-scale training and evaluation setup."""
from dataclasses import dataclass, asdict, fields, replace


@dataclass(frozen=True)
class Config:
    name: str                      # run name: checkpoints go to <out>/<name>/
    dataset: str                   # 'cifar10' | 'celeba' | 'celeba_hq' | 'bedroom' | 'mnist' | 'fashionmnist'
    image_size: int
    channels: int = 3

    # U-Net (DDPM paper defaults)
    base_ch: int = 128
    ch_mults: tuple = (1, 2, 2, 2)
    num_res_blocks: int = 2
    attn_resolutions: tuple = (16,)
    num_heads: int = 1             # DDPM uses single-head self-attention at 16x16
    dropout: float = 0.0

    # diffusion
    timesteps: int = 1000
    schedule: str = 'linear'       # 'linear' (paper) | 'cosine'
    beta_start: float = 1e-4
    beta_end: float = 0.02

    # training
    batch_size: int = 128          # total over all GPUs
    total_steps: int = 800_000
    lr: float = 2e-4
    warmup_steps: int = 5000
    grad_clip: float = 1.0
    ema_decay: float = 0.9999
    hflip: bool = True
    max_images: int = 0            # 0 = use every image
    seed: int = 42
    # True for checkpoints trained before 2026-12-13 (set automatically by config_from_dict): their time
    # embedding divides the frequencies by `half` (now `half - 1`) and their DDIM always clipped x0.
    legacy_ckpt: bool = False

    # DDIM evaluation defaults (per DDIM paper Appendix D.2)
    ddim_steps: int = 100
    ddim_spacing: str = 'linear'   # 'quad' for CIFAR-10, 'linear' for CelebA/LSUN
    ddim_eta: str = '0.0'          # float string or 'hat'
    fid_num: int = 50_000          # paper reports FID/IS on 50k generated samples

    def to_dict(self):
        return asdict(self)


PRESETS = {
    # CIFAR-10 (32x32, 35.7M params, 800k steps): exact DDPM paper setup + DDIM quad spacing
    'cifar10': Config(
        name='cifar10', dataset='cifar10', image_size=32,
        base_ch=128, ch_mults=(1, 2, 2, 2), num_heads=1, dropout=0.1,
        batch_size=128, total_steps=800_000, lr=2e-4, hflip=True,
        ddim_spacing='quad',
    ),
    'cifar10_cosine': Config(
        name='cifar10_cosine', dataset='cifar10', image_size=32,
        base_ch=128, ch_mults=(1, 2, 2, 2), num_heads=1, dropout=0.1,
        schedule='cosine', batch_size=128, total_steps=800_000, lr=2e-4, hflip=True,
        ddim_spacing='linear',  # Improved DDPM Footnote 1: avoid quad spacing with cosine
    ),
    # CelebA 64x64 (DDIM Appendix D.1: 5 resolutions 64->4, StyleGAN crop, linear DDIM)
    'celeba': Config(
        name='celeba', dataset='celeba', image_size=64,
        base_ch=128, ch_mults=(1, 2, 2, 2, 4), num_heads=1, dropout=0.0,
        batch_size=128, total_steps=500_000, lr=2e-4, hflip=True,
        ddim_spacing='linear',
    ),
    'celeba_cosine': Config(
        name='celeba_cosine', dataset='celeba', image_size=64,
        base_ch=128, ch_mults=(1, 2, 2, 2, 4), num_heads=1, dropout=0.0,
        schedule='cosine', batch_size=128, total_steps=500_000, lr=2e-4, hflip=True,
        ddim_spacing='linear',
    ),
    # Alias kept for convenience / existing run names
    'celeba64': Config(
        name='celeba64', dataset='celeba', image_size=64,
        base_ch=128, ch_mults=(1, 2, 2, 2, 4), num_heads=1, dropout=0.0,
        batch_size=128, total_steps=500_000, lr=2e-4, hflip=True,
        ddim_spacing='linear',
    ),
    'celeba64_cosine': Config(
        name='celeba64_cosine', dataset='celeba', image_size=64,
        base_ch=128, ch_mults=(1, 2, 2, 2, 4), num_heads=1, dropout=0.0,
        schedule='cosine', batch_size=128, total_steps=500_000, lr=2e-4, hflip=True,
        ddim_spacing='linear',
    ),
    # CelebA-HQ 256x256 (DDPM Appendix B: 6 resolutions 256->4, 114M params, lr 2e-5, 500k steps)
    'celeba_hq': Config(
        name='celeba_hq', dataset='celeba_hq', image_size=256,
        base_ch=128, ch_mults=(1, 1, 2, 2, 4, 4), num_heads=1, dropout=0.0,
        batch_size=64, total_steps=500_000, lr=2e-5, hflip=True,
        ddim_spacing='linear',
    ),
    # LSUN Bedroom 256x256 (DDPM Appendix B: 6 resolutions 256->4, 114M params, NO hflip, 2.4M steps)
    'bedroom': Config(
        name='bedroom', dataset='bedroom', image_size=256,
        base_ch=128, ch_mults=(1, 1, 2, 2, 4, 4), num_heads=1, dropout=0.0,
        batch_size=64, total_steps=2_400_000, lr=2e-5, hflip=False,
        ddim_spacing='linear',
    ),
    # Faster 64x64 LSUN Bedroom variant with fixed 5-level U-Net (64->4) and hflip=False
    'bedroom64': Config(
        name='bedroom64', dataset='bedroom', image_size=64,
        base_ch=128, ch_mults=(1, 1, 2, 2, 4), num_heads=1, dropout=0.0,
        batch_size=64, total_steps=500_000, lr=2e-4, hflip=False,
        ddim_spacing='linear',
    ),
    'bedroom64_cosine': Config(
        name='bedroom64_cosine', dataset='bedroom', image_size=64,
        base_ch=128, ch_mults=(1, 1, 2, 2, 4), num_heads=1, dropout=0.0,
        schedule='cosine', batch_size=64, total_steps=500_000, lr=2e-4, hflip=False,
        ddim_spacing='linear',
    ),
    # Lightweight sanity-check presets
    'mnist': Config(
        name='mnist', dataset='mnist', image_size=32, channels=1,
        base_ch=64, ch_mults=(1, 2, 2, 2), num_heads=1,
        hflip=False, total_steps=30_000, warmup_steps=1000,
        ddim_spacing='linear',
    ),
    'fashion_mnist': Config(
        name='fashion_mnist', dataset='fashionmnist', image_size=32, channels=1,
        base_ch=64, ch_mults=(1, 2, 2, 2), num_heads=1,
        hflip=False, total_steps=40_000, warmup_steps=1000,
        ddim_spacing='linear',
    ),
}


def get_config(run, **overrides):
    if run not in PRESETS:
        raise ValueError(f"Unknown run '{run}'. Choose from {list(PRESETS)}")
    return replace(PRESETS[run], **{k: v for k, v in overrides.items() if v is not None})


def config_from_dict(d):
    valid = {f.name for f in fields(Config)}
    filtered = {k: v for k, v in d.items() if k in valid}
    for key in ('ch_mults', 'attn_resolutions'):
        if key in filtered:
            filtered[key] = tuple(filtered[key])
    if 'legacy_ckpt' not in d and 'ddim_eta' not in d:   # old configs have no DDIM fields
        filtered['legacy_ckpt'] = True
    return Config(**filtered)
