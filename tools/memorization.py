"""L2 memorization check: nearest training image (pixel-space L2) for each generated sample.

    PYTHONPATH=. python tools/memorization.py --ckpt checkpoints/cifar10_cosine/latest.pt --num 10000 [--vae-dir <VAE folder>]

For every sample we report d1 = L2 distance to its nearest training image and d1/d2 (d2 = 2nd
nearest; a ratio near 0 means a near-copy). Baseline: the real MNIST test set vs. train, so
"generated" can be judged against how close genuinely new images are. Pixels are in [-1, 1],
padded to 32x32 and flattened. With --vae-dir the VAE (decoder fed z ~ N(0, I)) goes through
the same measurement, on the same train reference, for a like-for-like comparison.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

from src.data import cache_path
from src.diffusion import Diffusion
from src.utils import load_ema_model


def nearest_two(query, ref, chunk=500):
    """query (Q, D), ref (R, D) float tensors on the same device -> (Q, 2) smallest L2 dists."""
    out = []
    ref_sq = (ref ** 2).sum(1)
    for i in range(0, len(query), chunk):
        q = query[i:i + chunk]
        d2 = (q ** 2).sum(1, keepdim=True) - 2 * q @ ref.T + ref_sq[None]
        out.append(d2.clamp_min(0).topk(2, dim=1, largest=False).values.sqrt())
    return torch.cat(out)


def summarize(d, name):
    d1, d2 = d[:, 0], d[:, 1]
    ratio = d1 / d2.clamp_min(1e-8)
    return {name: {'mean_L2': d1.mean().item(), 'median_L2': d1.median().item(),
                   'min_L2': d1.min().item(), 'mean_ratio_d1_d2': ratio.mean().item(),
                   'frac_ratio_lt_0.5': (ratio < 0.5).float().mean().item()}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--num', type=int, default=10000)
    p.add_argument('--vae-dir', help='folder with pyimagesearch/ and output/model_weights/best_vae.pt')
    p.add_argument('--data-root', default='data', help='where torchvision MNIST lives / is downloaded')
    p.add_argument('--num-ref', type=int, default=60000, help='training images searched')
    p.add_argument('--batch', type=int, default=250)
    p.add_argument('--steps', type=int, default=100, help='DDIM steps')
    p.add_argument('--cache-dir')
    p.add_argument('--out', default='report')
    args = p.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else
                          'mps' if torch.backends.mps.is_available() else 'cpu')
    model, cfg, step = load_ema_model(args.ckpt, device)
    diffusion = Diffusion(cfg, device)

    def to_flat(u8):   # uint8 (N, C, H, W) -> float [-1, 1], flattened
        return (torch.as_tensor(np.asarray(u8)).float().div(127.5).sub(1)).flatten(1).to(device)

    def quantize(x):   # [-1, 1] float -> same 256 levels as the real uint8 images
        return ((x.clamp(-1, 1) + 1) * 127.5).round().div(127.5).sub(1).flatten(1).float()

    real = np.load(cache_path(cfg, args.cache_dir), mmap_mode='r')
    ref = to_flat(real[:args.num_ref])

    from torchvision import datasets
    cls = {'mnist': datasets.MNIST, 'fashionmnist': datasets.FashionMNIST}[cfg.dataset]
    test = cls(root=args.data_root, train=False, download=True).data.numpy()
    test = np.pad(test, ((0, 0), (2, 2), (2, 2)))[:args.num, None]

    g = torch.Generator().manual_seed(1234)
    fake = []
    for start in range(0, args.num, args.batch):
        size = min(args.batch, args.num - start)
        x = diffusion.sample(model, (size, cfg.channels, cfg.image_size, cfg.image_size),
                             steps=args.steps, generator=g)
        fake.append(quantize(x))
    fake = torch.cat(fake)

    result = {'run': cfg.name, 'step': step, 'num_samples': args.num, 'num_ref': len(ref),
              'ddim_steps': args.steps}
    result.update(summarize(nearest_two(fake, ref), 'ddpm_vs_train'))
    result.update(summarize(nearest_two(to_flat(test), ref), 'real_test_vs_train'))

    if args.vae_dir:
        sys.path.insert(0, args.vae_dir)
        from pyimagesearch import network
        enc = network.Encoder(32, 2)
        dec = network.Decoder(2, (128, 4, 4))
        vae = network.VAE(enc, dec)
        vae.load_state_dict(torch.load(os.path.join(args.vae_dir, 'output/model_weights/best_vae.pt'),
                                       map_location='cpu')['vae'])
        dec = vae.decoder.to(device).eval()
        torch.manual_seed(1234)
        with torch.no_grad():
            x = dec(torch.randn(args.num, 2, device=device)) * 2 - 1   # sigmoid [0,1] -> [-1,1]
        result.update(summarize(nearest_two(quantize(x), ref), 'vae_vs_train'))

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f'memorization_{cfg.name}_{step}.json')
    with open(path, 'w') as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
