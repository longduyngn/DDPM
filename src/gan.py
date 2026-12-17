"""GAN architectures (Baseline 1: SNGAN/SAGAN-ResNet, Baseline 3: DCGAN) and sampling helpers."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm


def _sn(module, enabled=True):
    return spectral_norm(module) if enabled else module


def _resolve_mults(image_size, ch_mults, default_mode='sngan'):
    n_stages = int(math.log2(image_size)) - 2
    assert 2 ** (n_stages + 2) == image_size, f'image_size must be power of 2 >= 8, got {image_size}'
    if ch_mults and len(ch_mults) == n_stages:
        return tuple(ch_mults)
    if default_mode == 'sngan' and n_stages == 3:
        return (1, 1, 1)
    return tuple(min(2 ** i, 8) for i in range(n_stages))


class SelfAttention(nn.Module):
    """SAGAN-style scaled dot-product self-attention with learnable residual scale gamma=0."""

    def __init__(self, ch, num_heads=1, use_sn=False):
        super().__init__()
        self.num_heads = num_heads
        self.qkv = _sn(nn.Conv2d(ch, ch * 3, 1, bias=False), use_sn)
        self.proj = _sn(nn.Conv2d(ch, ch, 1, bias=False), use_sn)
        self.gamma = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.qkv(x).reshape(b, 3, self.num_heads, c // self.num_heads, h * w)
        q, k, v = qkv.transpose(-1, -2).unbind(dim=1)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(-1, -2).reshape(b, c, h, w)
        return x + self.gamma * self.proj(out)


class GenResBlock(nn.Module):
    """SNGAN/SAGAN upsampling residual block: BN -> ReLU -> Upsample -> Conv -> BN -> ReLU -> Conv."""

    def __init__(self, in_ch, out_ch, upsample=True, use_sn=False):
        super().__init__()
        self.upsample = upsample
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.conv1 = _sn(nn.Conv2d(in_ch, out_ch, 3, padding=1), use_sn)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.conv2 = _sn(nn.Conv2d(out_ch, out_ch, 3, padding=1), use_sn)
        self.skip = _sn(nn.Conv2d(in_ch, out_ch, 1), use_sn) if (in_ch != out_ch or upsample) else nn.Identity()

    def forward(self, x):
        h = F.relu(self.bn1(x), inplace=True)
        if self.upsample:
            h = F.interpolate(h, scale_factor=2.0, mode='nearest')
        h = self.conv1(h)
        h = self.conv2(F.relu(self.bn2(h), inplace=True))
        s = F.interpolate(x, scale_factor=2.0, mode='nearest') if self.upsample else x
        return h + self.skip(s)


class DiscResBlock(nn.Module):
    """SNGAN spectral-norm residual block (no BatchNorm, AvgPool downsampling)."""

    def __init__(self, in_ch, out_ch, downsample=True, first=False):
        super().__init__()
        self.first = first
        self.downsample = downsample
        self.conv1 = spectral_norm(nn.Conv2d(in_ch, out_ch, 3, padding=1))
        self.conv2 = spectral_norm(nn.Conv2d(out_ch, out_ch, 3, padding=1))
        self.learn_skip = first or (in_ch != out_ch) or downsample
        self.skip = spectral_norm(nn.Conv2d(in_ch, out_ch, 1)) if self.learn_skip else nn.Identity()

    def forward(self, x):
        h = x if self.first else F.relu(x, inplace=False)
        h = self.conv2(F.relu(self.conv1(h), inplace=True))
        if self.downsample:
            h = F.avg_pool2d(h, 2)
        if self.first:
            s = self.skip(F.avg_pool2d(x, 2)) if self.downsample else self.skip(x)
        else:
            s = self.skip(x)
            if self.downsample:
                s = F.avg_pool2d(s, 2)
        return h + s


class SNGANGenerator(nn.Module):
    """Miyato et al. (2018) / SAGAN multi-scale ResNet Generator (supports 32, 64, 256)."""

    def __init__(self, cfg):
        super().__init__()
        ch = cfg.base_ch
        mults = _resolve_mults(cfg.image_size, cfg.ch_mults, 'sngan')
        gen_mults = list(reversed(mults))  # low-res (4x4) -> high-res (image_size)
        use_sn = getattr(cfg, 'sn_g', False)

        self.z_dim = cfg.z_dim
        self.init_ch = ch * gen_mults[0]
        self.fc = _sn(nn.Linear(cfg.z_dim, self.init_ch * 4 * 4), use_sn)

        layers = []
        cur_ch = self.init_ch
        res = 4
        for mult in gen_mults:
            out_ch = ch * mult
            layers.append(GenResBlock(cur_ch, out_ch, upsample=True, use_sn=use_sn))
            cur_ch = out_ch
            res *= 2
            if res in cfg.attn_resolutions:
                layers.append(SelfAttention(cur_ch, num_heads=cfg.num_heads, use_sn=use_sn))
        self.blocks = nn.Sequential(*layers)
        self.bn_out = nn.BatchNorm2d(cur_ch)
        self.conv_out = _sn(nn.Conv2d(cur_ch, cfg.channels, 3, padding=1), use_sn)

    def forward(self, z):
        h = self.fc(z).view(z.shape[0], self.init_ch, 4, 4)
        h = self.blocks(h)
        return torch.tanh(self.conv_out(F.relu(self.bn_out(h), inplace=True)))


class SNGANDiscriminator(nn.Module):
    """Miyato et al. (2018) Spectral-Norm ResNet Discriminator with global sum pooling.

    For 32x32 (Table 4b), downsamples twice (32->16->8) followed by two 8x8 ResBlocks.
    For 64x64 / 256x256 (Table 6), downsamples at every stage down to 4x4 + one 4x4 ResBlock.
    """

    def __init__(self, cfg):
        super().__init__()
        ch = cfg.d_base_ch or cfg.base_ch
        mults = _resolve_mults(cfg.image_size, cfg.ch_mults, 'sngan')
        layers = []
        cur_ch = cfg.channels
        res = cfg.image_size
        is_cifar_table4 = (cfg.image_size == 32 and len(mults) == 3)
        for i, mult in enumerate(mults):
            out_ch = ch * mult
            down = not (is_cifar_table4 and i == len(mults) - 1)
            layers.append(DiscResBlock(cur_ch, out_ch, downsample=down, first=(i == 0)))
            cur_ch = out_ch
            if down:
                res //= 2
            if res in cfg.attn_resolutions:
                layers.append(SelfAttention(cur_ch, num_heads=cfg.num_heads, use_sn=True))
        layers.append(DiscResBlock(cur_ch, cur_ch, downsample=False, first=False))
        self.blocks = nn.Sequential(*layers)
        self.fc = spectral_norm(nn.Linear(cur_ch, 1))

    def forward(self, x):
        h = F.relu(self.blocks(x), inplace=True)
        h = h.sum(dim=(2, 3))
        return self.fc(h).squeeze(-1)


def _dcgan_init(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(m.weight, 0.0, 0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.zeros_(m.bias)


class DCGANGenerator(nn.Module):
    """Radford et al. (2015) DCGAN Generator (BatchNorm + ReLU + Tanh, supports 32, 64, 256)."""

    def __init__(self, cfg):
        super().__init__()
        ch = cfg.base_ch
        mults = _resolve_mults(cfg.image_size, cfg.ch_mults, 'dcgan')
        gen_mults = list(reversed(mults))  # e.g. (8, 4, 2, 1) for 64x64
        self.z_dim = cfg.z_dim

        cur_ch = ch * gen_mults[0]
        layers = [
            nn.ConvTranspose2d(cfg.z_dim, cur_ch, 4, 1, 0, bias=False),
            nn.BatchNorm2d(cur_ch),
            nn.ReLU(inplace=True),
        ]
        for i, mult in enumerate(gen_mults):
            if i == len(gen_mults) - 1:
                layers += [nn.ConvTranspose2d(cur_ch, cfg.channels, 4, 2, 1, bias=False), nn.Tanh()]
            else:
                next_ch = ch * gen_mults[i + 1]
                layers += [
                    nn.ConvTranspose2d(cur_ch, next_ch, 4, 2, 1, bias=False),
                    nn.BatchNorm2d(next_ch),
                    nn.ReLU(inplace=True),
                ]
                cur_ch = next_ch
        self.net = nn.Sequential(*layers)
        self.apply(_dcgan_init)

    def forward(self, z):
        return self.net(z[:, :, None, None])


class DCGANDiscriminator(nn.Module):
    """Radford et al. (2015) DCGAN Discriminator (BatchNorm + LeakyReLU 0.2, supports 32, 64, 256)."""

    def __init__(self, cfg):
        super().__init__()
        ch = cfg.d_base_ch or cfg.base_ch
        mults = _resolve_mults(cfg.image_size, cfg.ch_mults, 'dcgan')
        first_ch = ch * mults[0]
        layers = [
            nn.Conv2d(cfg.channels, first_ch, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
        ]
        cur_ch = first_ch
        for mult in mults[1:]:
            next_ch = ch * mult
            layers += [
                nn.Conv2d(cur_ch, next_ch, 4, 2, 1, bias=False),
                nn.BatchNorm2d(next_ch),
                nn.LeakyReLU(0.2, inplace=True),
            ]
            cur_ch = next_ch
        layers.append(nn.Conv2d(cur_ch, 1, 4, 1, 0, bias=False))
        self.net = nn.Sequential(*layers)
        self.apply(_dcgan_init)

    def forward(self, x):
        return self.net(x).view(x.shape[0])


def build_gan(cfg):
    """Instantiate (Generator, Discriminator) pair for cfg.model_type."""
    if cfg.model_type == 'sngan':
        return SNGANGenerator(cfg), SNGANDiscriminator(cfg)
    if cfg.model_type == 'dcgan':
        return DCGANGenerator(cfg), DCGANDiscriminator(cfg)
    raise ValueError(f"Unknown GAN model_type '{cfg.model_type}'")


def gan_d_loss(model_type, d_real, d_fake):
    """Discriminator hinge loss (Miyato et al. Eq. 16) or non-saturating BCE (Goodfellow et al.)."""
    return gan_d_loss_part(model_type, d_real, True) + gan_d_loss_part(model_type, d_fake, False)


def gan_d_loss_part(model_type, logits, is_real):
    """Single-branch discriminator loss so real and fake passes can backprop independently."""
    x = logits.float()
    if model_type == 'sngan':
        return F.relu(1.0 - x).mean() if is_real else F.relu(1.0 + x).mean()
    if model_type == 'dcgan':
        target = torch.ones_like(x) if is_real else torch.zeros_like(x)
        return F.binary_cross_entropy_with_logits(x, target)
    raise ValueError(f"Unknown GAN model_type '{model_type}'")


def gan_g_loss(model_type, d_fake):
    """Generator hinge loss (Miyato et al. Eq. 17) or non-saturating BCE (Radford et al.)."""
    f = d_fake.float()
    if model_type == 'sngan':
        return -f.mean()
    if model_type == 'dcgan':
        return F.binary_cross_entropy_with_logits(f, torch.ones_like(f))
    raise ValueError(f"Unknown GAN model_type '{model_type}'")


@torch.no_grad()
def sample_gan(generator, batch_size, z_dim, device, rng=None):
    z = torch.randn((batch_size, z_dim), generator=rng, device='cpu').to(device)
    return generator(z)


def _slerp(a, b, alpha):
    a_u = a / a.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    b_u = b / b.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    omega = (a_u * b_u).sum(dim=-1, keepdim=True).clamp(-1.0 + 1e-6, 1.0 - 1e-6).acos()
    sin_o = omega.sin()
    w0 = torch.sin((1.0 - alpha) * omega) / sin_o
    w1 = torch.sin(alpha * omega) / sin_o
    linear = (1.0 - alpha) * a + alpha * b
    return torch.where(sin_o.abs() > 1e-4, w0 * a + w1 * b, linear)


@torch.no_grad()
def sample_gan_slerp_line(generator, z_dim, device, n_pairs=4, n_interp=8, rng=None):
    z0 = torch.randn((n_pairs, z_dim), generator=rng, device='cpu').to(device)
    z1 = torch.randn((n_pairs, z_dim), generator=rng, device='cpu').to(device)
    alphas = torch.linspace(0.0, 1.0, n_interp, device=device)
    zs = torch.cat([_slerp(z0, z1, a) for a in alphas], dim=0)
    zs = zs.view(n_interp, n_pairs, z_dim).transpose(0, 1).reshape(n_pairs * n_interp, z_dim)
    return generator(zs)


@torch.no_grad()
def sample_gan_slerp_grid(generator, z_dim, device, size=8, rng=None):
    corners = torch.randn((4, z_dim), generator=rng, device='cpu').to(device)
    t = torch.linspace(0.0, 1.0, size, device=device)
    zs = []
    for v in t:
        top = _slerp(corners[0:1], corners[1:2], v)
        bot = _slerp(corners[2:3], corners[3:4], v)
        for u in t:
            zs.append(_slerp(top, bot, u))
    z_all = torch.cat(zs, dim=0)
    return torch.cat([generator(z_all[i:i + 16]) for i in range(0, len(z_all), 16)], dim=0)
