"""Nearest-neighbour memorization audit: pixel-space and Inception-feature-space L2.

    PYTHONPATH=. python tools/memorization.py --ckpt checkpoints/mnist/latest.pt --num 10000 \
        [--vae-dir <folder with pyimagesearch/ and output/model_weights/best_vae.pt>]

For every query image x (a generated sample, or a real test image used as the baseline) we find the
two nearest TRAIN images and report
  d1 = L2 distance to the nearest train image,   r = d1 / d2   (d2 = distance to the 2nd nearest;
                                                               Carlini et al. 2023: r << 1 = near-copy).
Queries: DDPM samples, real test images (= the "how close is a genuinely new image" baseline) and,
for MNIST, VAE samples (z ~ N(0, I) through the decoder). Everything uses the same train reference,
the same uint8 quantisation and pixels in [-1, 1].

Summary numbers (per query set): mean / median / p5 / min of d1, mean r, fraction r < 0.5 and < 0.7,
fraction of d1 below the 5th percentile of the real-test baseline (about 5% by construction for real
data; clearly more means copying) and the generalisation gap  mean d1(test) - mean d1(generated).
Also writes d1 histograms and strips "generated image (top) vs. its nearest train image (bottom)".
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

from src.data import ArrayData
from src.diffusion import Diffusion
from src.utils import load_ema_model


def nearest_two(query, ref, chunk=500):
    """query (Q, D), ref (R, D) -> distances (Q, 2) and indices (Q, 2) of the 2 nearest ref rows."""
    dists, idxs = [], []
    ref_sq = (ref ** 2).sum(1)
    for i in range(0, len(query), chunk):
        q = query[i:i + chunk]
        d2 = (q ** 2).sum(1, keepdim=True) - 2 * q @ ref.T + ref_sq[None]
        v, ix = d2.clamp_min(0).topk(2, dim=1, largest=False)
        dists.append(v.sqrt())
        idxs.append(ix)
    return torch.cat(dists).cpu(), torch.cat(idxs).cpu()


def summarize(d, baseline_p5=None):
    d1, d2 = d[:, 0], d[:, 1]
    ratio = d1 / d2.clamp_min(1e-8)
    out = {'mean_d1': d1.mean().item(), 'median_d1': d1.median().item(),
           'p5_d1': d1.quantile(0.05).item(), 'min_d1': d1.min().item(),
           'mean_ratio_d1_d2': ratio.mean().item(),
           'frac_ratio_lt_0.5': (ratio < 0.5).float().mean().item(),
           'frac_ratio_lt_0.7': (ratio < 0.7).float().mean().item()}
    if baseline_p5 is not None:
        out['frac_d1_below_test_p5'] = (d1 < baseline_p5).float().mean().item()
    return out


def to_flat(u8):
    """uint8 (N, C, H, W) tensor -> float [-1, 1], flattened."""
    return u8.float().div(127.5).sub(1).flatten(1)


@torch.no_grad()
def inception_features(u8, device, batch=500):
    from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
    fe = FeatureExtractorInceptionV3('inception-v3-compat', ['2048']).to(device).eval()
    out = []
    for i in range(0, len(u8), batch):
        x = u8[i:i + batch].to(device)
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        f = fe(x)
        out.append((f[0] if isinstance(f, (tuple, list)) else f).float())
    return torch.cat(out)


def audit(queries, ref, baseline_key='real_test'):
    """queries: {name: tensor (N, D)} -> ({name: summary}, {name: (dists, idx)})."""
    raw = {name: nearest_two(q, ref) for name, q in queries.items()}
    p5 = raw[baseline_key][0][:, 0].quantile(0.05).item()
    summary = {name: summarize(d, p5) for name, (d, _) in raw.items()}
    base = summary[baseline_key]['mean_d1']
    for name in summary:
        if name != baseline_key:
            summary[name]['gap_mean_d1_test_minus_gen'] = base - summary[name]['mean_d1']
    return summary, raw


def save_hist(raw, title, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.6))
    hi = max(d[:, 0].max().item() for d, _ in raw.values())
    lo = min(d[:, 0].min().item() for d, _ in raw.values())
    bins = np.linspace(lo, hi, 60)
    for name, (d, _) in raw.items():
        ax.hist(d[:, 0].numpy(), bins=bins, alpha=0.5, density=True, label=name)
    ax.set_xlabel('d1: L2 distance to nearest train image')
    ax.set_ylabel('density')
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_strip(gen_u8, train_u8, d, idx, title, path, k=5):
    """Top row: the k closest generated images and k random ones; bottom row: their nearest train image."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    order = d[:, 0].argsort()[:k].tolist()
    rng = np.random.RandomState(0)
    pick = order + rng.choice(len(gen_u8), k, replace=False).tolist()
    fig, axes = plt.subplots(2, 2 * k, figsize=(1.3 * 2 * k, 3.2))
    for j, i in enumerate(pick):
        for row, img in enumerate((gen_u8[i], train_u8[idx[i, 0]])):
            a = img.permute(1, 2, 0).numpy()
            axes[row, j].imshow(a[..., 0] if a.shape[-1] == 1 else a, cmap='gray', vmin=0, vmax=255)
            axes[row, j].axis('off')
        axes[0, j].set_title(f'd1={d[i, 0]:.1f}', fontsize=7)
    fig.suptitle(f'{title}: top = generated ({k} closest | {k} random), bottom = nearest train image',
                 fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def load_vae(vae_dir, device):
    sys.path.insert(0, vae_dir)
    from pyimagesearch import network
    vae = network.VAE(network.Encoder(32, 2), network.Decoder(2, (128, 4, 4)))
    vae.load_state_dict(torch.load(os.path.join(vae_dir, 'output/model_weights/best_vae.pt'),
                                   map_location='cpu')['vae'])
    return vae.decoder.to(device).eval()


def load_u8(cfg, device, cache_dir, split, limit=None):
    data = ArrayData(cfg, 256, device, seed=0, cache_dir=cache_dir, split=split)
    n = len(data) if limit is None else min(limit, len(data))
    parts = [torch.from_numpy(np.asarray(data.get_batch_uint8(np.arange(s, min(s + 2000, n)))))
             for s in range(0, n, 2000)]
    return torch.cat(parts)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--num', type=int, default=10000, help='generated samples (and test queries)')
    p.add_argument('--vae-dir', help='MNIST VAE folder (pyimagesearch/ + output/model_weights/best_vae.pt)')
    p.add_argument('--steps', type=int, help='DDIM steps (default: from the checkpoint config)')
    p.add_argument('--batch', type=int, default=250)
    p.add_argument('--cache-dir')
    p.add_argument('--no-features', action='store_true')
    p.add_argument('--out', default='report')
    args = p.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else
                          'mps' if torch.backends.mps.is_available() else 'cpu')
    model, cfg, step = load_ema_model(args.ckpt, device)
    diffusion = Diffusion(cfg, device)
    steps = args.steps or cfg.ddim_steps

    train = load_u8(cfg, device, args.cache_dir, 'train')
    test = load_u8(cfg, device, args.cache_dir, 'test', args.num)

    g = torch.Generator().manual_seed(1234)
    fake = []
    for start in range(0, args.num, args.batch):
        size = min(args.batch, args.num - start)
        x = diffusion.sample(model, (size, cfg.channels, cfg.image_size, cfg.image_size), steps=steps,
                             eta=cfg.ddim_eta, spacing=cfg.ddim_spacing, generator=g)
        fake.append(((x.clamp(-1, 1) + 1) * 127.5).round().byte().cpu())
    sets = {'ddpm': torch.cat(fake), 'real_test': test}

    if args.vae_dir and cfg.dataset == 'mnist':
        dec = load_vae(args.vae_dir, device)
        torch.manual_seed(1234)
        with torch.no_grad():
            sets['vae'] = (dec(torch.randn(args.num, 2, device=device)) * 255).round().byte().cpu()

    result = {'run': cfg.name, 'step': step, 'num_samples': args.num, 'num_train_ref': len(train),
              'ddim_steps': steps, 'dim': int(np.prod(train.shape[1:]))}
    os.makedirs(args.out, exist_ok=True)
    tag = f'{cfg.name}_{step}'

    spaces = {'pixel': lambda u8: to_flat(u8).to(device)}
    if not args.no_features:
        spaces['inception_feature'] = lambda u8: inception_features(u8, device)
    for space, embed in spaces.items():
        ref = embed(train)
        summary, raw = audit({n: embed(u8) for n, u8 in sets.items()}, ref)
        del ref
        result[space] = summary
        title = f'{cfg.name}: {space}-space nearest train image'
        save_hist(raw, title, os.path.join(args.out, f'nn_hist_{space}_{tag}.png'))
        for name in sets:
            if name != 'real_test' and (space == 'pixel' or name == 'ddpm'):
                save_strip(sets[name], train, *raw[name], f'{cfg.name} {name} ({space})',
                           os.path.join(args.out, f'nn_strip_{space}_{name}_{tag}.png'))

    with open(os.path.join(args.out, f'memorization_{tag}.json'), 'w') as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
