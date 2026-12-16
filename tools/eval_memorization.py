"""Unified post-hoc evaluation: Sample Quality, Mode Collapse & L2 Nearest-Neighbor Memorization.

Compare DDPM, VAE, SNGAN, and DCGAN side-by-side on identical splits and metrics:
    python tools/eval_memorization.py --dataset cifar10 --runs cifar10 cifar10_sngan cifar10_dcgan --gen-dirs vae:path/to/vae_pngs
    python tools/eval_memorization.py --dataset cifar10 --ckpts ddpm:runs/cifar10/ema_0100000.pt sngan:runs/cifar10_sngan/latest.pt
"""
import argparse
import glob
import json
import os
import shutil
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torchvision.utils import make_grid

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.config import get_config
from src.data import ArrayData, prepare, resolve_cache
from src.diffusion import Diffusion
from src.gan import sample_gan
from src.metrics import (
    _topk_indices,
    compute_l2_memorization,
    compute_mode_coverage_metrics,
    extract_inception_features,
    load_data_u8,
    load_or_extract_real_features,
)
from src.utils import find_checkpoint, load_ema_model


def _dataset_preset(dataset):
    return {
        'fashionmnist': 'fashion_mnist',
        'celeba': 'celeba64',
        'bedroom': 'bedroom',
    }.get(dataset, dataset)


def _save_pngs_u8(arr_u8, folder, start=0):
    os.makedirs(folder, exist_ok=True)
    for i, img in enumerate(arr_u8):
        hwc = img.transpose(1, 2, 0)
        if hwc.shape[-1] == 1:
            hwc = np.repeat(hwc, 3, axis=-1)
        Image.fromarray(hwc).save(os.path.join(folder, f'{start + i:06d}.png'))


def _sample_ckpt_to_dir(ckpt_path, out_dir, num, batch_size, ddim_steps, device, seed=1234):
    existing = sorted(glob.glob(os.path.join(out_dir, '*.png')))
    if len(existing) >= num:
        print(f'[mem] reusing {len(existing)} cached samples in {out_dir}', flush=True)
        return
    shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(out_dir, exist_ok=True)

    model, cfg, step = load_ema_model(ckpt_path, device)
    diffusion = Diffusion(cfg, device) if cfg.model_type == 'ddpm' else None
    rng = torch.Generator().manual_seed(seed)
    steps = ddim_steps or cfg.ddim_steps

    print(f'[mem] sampling {num} images from {ckpt_path} (step {step}, {cfg.model_type})...', flush=True)
    for start in range(0, num, batch_size):
        bs = min(batch_size, num - start)
        if cfg.model_type == 'ddpm':
            x = diffusion.sample(
                model, (bs, cfg.channels, cfg.image_size, cfg.image_size),
                sampler='ddim', steps=steps, eta=cfg.ddim_eta, spacing=cfg.ddim_spacing, generator=rng,
            )
        else:
            x = sample_gan(model, bs, cfg.z_dim, device, rng=rng)
        u8 = ((x.clamp(-1.0, 1.0) + 1.0) * 127.5).round().byte().cpu().numpy()
        _save_pngs_u8(u8, out_dir, start=start)


def _resolve_ckpt(run_name, runs_root):
    ckpt = find_checkpoint(run_name, runs_root)
    if ckpt:
        return ckpt
    emas = sorted(glob.glob(os.path.join(runs_root, run_name, 'ema_*.pt')))
    if emas:
        return emas[-1]
    raise FileNotFoundError(f'No checkpoint found for run "{run_name}" under {runs_root}')


def _topk_u8(query_u8, ref_u8, k=5, check_hflip=False, r_batch=2048, device=None):
    dev = device or (torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'))
    q = query_u8.to(dev).float().div(255.0).flatten(1)
    best_d = torch.full((len(q), k), float('inf'), device=dev)
    best_i = torch.zeros((len(q), k), dtype=torch.long, device=dev)
    best_f = torch.zeros((len(q), k), dtype=torch.bool, device=dev)
    for rs in range(0, len(ref_u8), r_batch):
        r_u8 = ref_u8[rs:rs + r_batch].to(dev)
        r = r_u8.float().div(255.0).flatten(1)
        dist = torch.cdist(q, r, p=2, compute_mode='donot_use_mm_for_euclid_dist')
        if check_hflip:
            rf = r_u8.flip(-1).float().div(255.0).flatten(1)
            dist_f = torch.cdist(q, rf, p=2, compute_mode='donot_use_mm_for_euclid_dist')
            use_flip = dist_f < dist
            dist = torch.minimum(dist, dist_f)
        else:
            use_flip = torch.zeros_like(dist, dtype=torch.bool)
        vals, inds = dist.topk(min(k, dist.shape[1]), dim=1, largest=False)
        flips = torch.gather(use_flip, 1, inds)
        inds = inds + rs

        cand_d = torch.cat([best_d, vals], dim=1)
        cand_i = torch.cat([best_i, inds], dim=1)
        cand_f = torch.cat([best_f, flips], dim=1)
        top_d, top_pos = cand_d.topk(k, dim=1, largest=False)
        best_d = top_d
        best_i = torch.gather(cand_i, 1, top_pos)
        best_f = torch.gather(cand_f, 1, top_pos)
    return best_d.cpu(), best_i.cpu(), best_f.cpu()


def _save_nn_grid(gen_u8, train_u8, d1, query_vecs, ref_vecs, ref_flip_vecs,
                  out_path, title, k=5, check_hflip=False, device=None):
    """Render 5 closest + 5 median generated images beside their Top-k training nearest neighbors."""
    n = len(d1)
    order = torch.argsort(d1)
    closest_idx = order[:min(5, n)]
    mid_start = max(0, n // 2 - 2)
    median_idx = order[mid_start:min(n, mid_start + 5)]
    picked = torch.cat([closest_idx, median_idx], dim=0)

    if query_vecs is None or ref_vecs is None:
        dists, nn_inds, flips = _topk_u8(
            gen_u8[picked], train_u8, k=k, check_hflip=check_hflip, device=device
        )
    else:
        dists, nn_inds, flips = _topk_indices(
            query_vecs[picked], ref_vecs, k=k, ref_flip=ref_flip_vecs, device=device
        )

    tiles = []
    for row_i, q_idx in enumerate(picked.tolist()):
        q_img = gen_u8[q_idx]
        if q_img.shape[0] == 1:
            q_img = q_img.repeat(3, 1, 1)
        tiles.append(q_img)
        for j in range(k):
            r_img = train_u8[nn_inds[row_i, j].item()]
            if flips[row_i, j].item():
                r_img = r_img.flip(-1)
            if r_img.shape[0] == 1:
                r_img = r_img.repeat(3, 1, 1)
            tiles.append(r_img)

    grid = make_grid(torch.stack(tiles).float() / 255.0, nrow=k + 1, padding=2, pad_value=1.0)
    fig, ax = plt.subplots(figsize=((k + 1) * 1.4, len(picked) * 1.15))
    ax.imshow(grid.permute(1, 2, 0).numpy())
    ax.axis('off')
    ax.set_title(f'{title}\n(Col 1: Gen [top 5 closest, bottom 5 median] | Cols 2-{k + 1}: Train NN)', fontsize=10)
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def _plot_histograms(dist_map, xlabel, title, out_path):
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for i, (label, arr) in enumerate(dist_map.items()):
        vals = arr.numpy()
        style = '--' if label == 'Test -> Train' else '-'
        lw = 2.2 if label == 'Test -> Train' else 1.7
        ax.hist(vals, bins=60, density=True, histtype='step', linestyle=style, linewidth=lw,
                color=f'C{i}', label=f'{label} (mean={vals.mean():.2f}, p05={np.percentile(vals, 5):.2f})')
    ax.set_xlabel(xlabel)
    ax.set_ylabel('Density')
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5)
    fig.savefig(out_path, dpi=140, bbox_inches='tight')
    plt.close(fig)


def _plot_mode_collapse_bars(results, out_path):
    labels = [r['label'] for r in results]
    panels = [
        ('fid', 'FID (lower is better)'),
        ('precision', 'Precision (higher = sharper)'),
        ('recall', 'Recall (higher = less mode collapse)'),
        ('coverage', 'Coverage k=5 (higher = better)'),
        ('modes_covered_100', 'Real Modes Covered (K=100)'),
        ('feat_diversity_ratio', 'Feature Diversity Ratio (Gen/Real)'),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.2))
    xs = np.arange(len(labels))
    for ax, (key, title) in zip(axes.flat, panels):
        vals = [r.get(key, float('nan')) for r in results]
        colors = [f'C{i}' for i in range(len(labels))]
        bars = ax.bar(xs, vals, color=colors, alpha=0.88)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, rotation=20, ha='right', fontsize=8.5)
        ax.set_title(title, fontsize=9.5)
        ax.grid(axis='y', alpha=0.3)
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f'{v:.3f}' if v < 10 else f'{v:.2f}',
                        ha='center', va='bottom', fontsize=8)
    fig.suptitle('Sample Quality & Mode Collapse Diagnostics Across Generative Models', fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches='tight')
    plt.close(fig)


def _write_markdown_table(results, test_stats, out_path):
    headers = [
        'Model', 'FID ↓', 'IS ↑', 'KID ↓', 'Precision ↑', 'Recall ↑',
        'Density ↑', 'Coverage ↑', 'Modes(100) ↑', 'Div Ratio',
        'Px d1 mean', 'Px Δ_mem', 'Px r<0.7', 'Feat d1 mean', 'Feat Δ_mem', 'Feat r<0.7'
    ]
    lines = ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |']

    def fmt(v, d=3):
        return '—' if v is None or (isinstance(v, float) and not np.isfinite(v)) else f'{v:.{d}f}'

    if test_stats:
        px = test_stats['pixel']
        ft = test_stats.get('feature', {})
        lines.append('| ' + ' | '.join([
            'Test -> Train (baseline)', '—', '—', '—', '—', '—', '—', '—', '—', '1.000',
            fmt(px['d1_mean']), '0.000', fmt(px['ratio_lt_0_7'], 4),
            fmt(ft.get('d1_mean')), '0.000', fmt(ft.get('ratio_lt_0_7'), 4) if ft else '—',
        ]) + ' |')

    for r in results:
        lines.append('| ' + ' | '.join([
            r['label'],
            fmt(r.get('fid'), 2),
            fmt(r.get('isc_mean'), 2),
            fmt(r.get('kid_mean'), 4),
            fmt(r.get('precision')),
            fmt(r.get('recall')),
            fmt(r.get('density')),
            fmt(r.get('coverage')),
            fmt(r.get('modes_covered_100')),
            fmt(r.get('feat_diversity_ratio')),
            fmt(r.get('mem_pixel_d1_mean')),
            fmt(r.get('mem_pixel_delta')),
            fmt(r.get('mem_pixel_ratio_lt_0_7'), 4),
            fmt(r.get('mem_feature_d1_mean')),
            fmt(r.get('mem_feature_delta')),
            fmt(r.get('mem_feature_ratio_lt_0_7'), 4),
        ]) + ' |')

    with open(out_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


def main():
    p = argparse.ArgumentParser(description='Cross-model Mode Collapse & L2 NN Memorization comparison')
    p.add_argument('--dataset', required=True,
                   choices=['cifar10', 'mnist', 'fashionmnist', 'celeba', 'celeba64', 'celeba_hq', 'bedroom', 'bedroom64'])
    p.add_argument('--cache-dir', default=None)
    p.add_argument('--runs-root', default='runs')
    p.add_argument('--runs', nargs='*', default=[], help='run names under --runs-root (e.g. cifar10 cifar10_sngan)')
    p.add_argument('--ckpts', nargs='*', default=[], help='label:path_to_ckpt specs')
    p.add_argument('--gen-dirs', nargs='*', default=[], help='label:path_to_png_dir specs (e.g. vae:path)')
    p.add_argument('--out-dir', default=None)
    p.add_argument('--num', type=int, default=5000, help='samples per model for eval/memorization')
    p.add_argument('--batch-size', type=int, default=250)
    p.add_argument('--ddim-steps', type=int, default=None)
    p.add_argument('--no-hflip-check', action='store_true', help='do not check horizontally flipped train images')
    p.add_argument('--skip-fidelity', action='store_true', help='skip torch-fidelity FID/IS/KID/PRC')
    args = p.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cfg = get_config(_dataset_preset(args.dataset))
    out_dir = args.out_dir or os.path.join('reports', f'compare_{args.dataset}')
    os.makedirs(out_dir, exist_ok=True)
    prepare(cfg, cache_dir=args.cache_dir)

    sources = []
    for r in args.runs:
        ckpt = _resolve_ckpt(r, args.runs_root)
        sdir = os.path.join(out_dir, 'samples', r)
        _sample_ckpt_to_dir(ckpt, sdir, args.num, args.batch_size, args.ddim_steps, device)
        sources.append((r, sdir))
    for spec in args.ckpts:
        label, ckpt = spec.split(':', 1)
        sdir = os.path.join(out_dir, 'samples', label)
        _sample_ckpt_to_dir(ckpt, sdir, args.num, args.batch_size, args.ddim_steps, device)
        sources.append((label, sdir))
    for spec in args.gen_dirs:
        label, folder = spec.split(':', 1)
        sources.append((label, folder))
    if not sources:
        raise ValueError('Provide at least one of --runs, --ckpts, or --gen-dirs')

    train_data = ArrayData(cfg, args.batch_size, device, seed=0, cache_dir=args.cache_dir, split='train')
    max_train_u8 = 10000 if cfg.image_size >= 256 else 50000
    train_u8 = load_data_u8(train_data, max_items=max_train_u8, seed=0)
    feat_train = load_or_extract_real_features(cfg, 'train', args.cache_dir, train_data, device, max_items=50000)
    check_hflip = cfg.hflip and (not args.no_hflip_check)

    real_png_dir = os.path.join(out_dir, '_real_train_png')
    if not args.skip_fidelity:
        if not os.path.isdir(real_png_dir) or len(os.listdir(real_png_dir)) < len(train_u8):
            _save_pngs_u8(train_u8.numpy(), real_png_dir)

    px_hist, ft_hist = {}, {}
    test_stats = None
    if resolve_cache(cfg, args.cache_dir, 'test')[0] is not None:
        test_data = ArrayData(cfg, args.batch_size, device, seed=0, cache_dir=args.cache_dir, split='test')
        n_test = min(args.num, len(test_data))
        test_u8 = load_data_u8(test_data, max_items=n_test, seed=0)
        feat_test = load_or_extract_real_features(cfg, 'test', args.cache_dir, test_data, device)
        test_stats, test_arrs = compute_l2_memorization(
            test_u8, train_u8, feat_gen=feat_test[:n_test], feat_train=feat_train,
            check_hflip=check_hflip, device=device,
        )
        px_hist['Test -> Train'] = test_arrs['pixel_d1']
        ft_hist['Test -> Train'] = test_arrs['feat_d1']

    import torch_fidelity

    results = []
    for label, sdir in sources:
        print(f'[mem] evaluating {label} from {sdir}...', flush=True)
        entry = {'label': label, 'dir': sdir}

        if not args.skip_fidelity:
            m = torch_fidelity.calculate_metrics(
                input1=sdir, input2=real_png_dir, cuda=(device.type == 'cuda'),
                fid=True, isc=(cfg.dataset == 'cifar10'),
                kid=min(args.num, len(train_u8)) >= 10,
                kid_subset_size=min(1000, args.num, len(train_u8)),
                prc=min(args.num, len(train_u8)) >= 10,
                prc_batch_size=2048, save_cpu_ram=True, verbose=False,
            )
            entry['fid'] = m.get('frechet_inception_distance')
            entry['isc_mean'] = m.get('inception_score_mean')
            entry['isc_std'] = m.get('inception_score_std')
            entry['kid_mean'] = m.get('kernel_inception_distance_mean')
            entry['precision'] = m.get('precision')
            entry['recall'] = m.get('recall')

        feat_gen = extract_inception_features(sdir, device, max_items=args.num)
        entry.update(compute_mode_coverage_metrics(feat_gen, feat_train, device=device))

        gen_u8 = load_data_u8(sdir, max_items=args.num, seed=0)
        if cfg.channels == 1 and gen_u8.shape[1] == 3:
            gen_u8 = gen_u8[:, :1]
        mem_stats, mem_arrs = compute_l2_memorization(
            gen_u8, train_u8, feat_gen=feat_gen, feat_train=feat_train,
            check_hflip=check_hflip, device=device,
        )
        for space, st in mem_stats.items():
            for k, v in st.items():
                entry[f'mem_{space}_{k}'] = v
            if test_stats and space in test_stats:
                entry[f'mem_{space}_delta'] = test_stats[space]['d1_mean'] - st['d1_mean']

        px_hist[label] = mem_arrs['pixel_d1']
        ft_hist[label] = mem_arrs['feat_d1']

        _save_nn_grid(
            gen_u8, train_u8, mem_arrs['pixel_d1'],
            None, None, None,
            os.path.join(out_dir, f'nn_grid_{label}_pixel.png'),
            f'{label}: Pixel-Space L2 Nearest Neighbors', check_hflip=check_hflip, device=device,
        )
        _save_nn_grid(
            gen_u8, train_u8, mem_arrs['feat_d1'],
            feat_gen, feat_train, None,
            os.path.join(out_dir, f'nn_grid_{label}_feat.png'),
            f'{label}: Inception Feature-Space L2 Nearest Neighbors', device=device,
        )
        results.append(entry)

    _plot_histograms(px_hist, 'Pixel L2 Nearest-Neighbor Distance d1 ([0,1])',
                     f'{args.dataset}: Pixel-Space Memorization Distribution',
                     os.path.join(out_dir, 'nn_hist_pixel.png'))
    _plot_histograms(ft_hist, 'Inception Feature L2 Nearest-Neighbor Distance d1',
                     f'{args.dataset}: Feature-Space Memorization Distribution',
                     os.path.join(out_dir, 'nn_hist_feat.png'))
    if not args.skip_fidelity:
        _plot_mode_collapse_bars(results, os.path.join(out_dir, 'mode_collapse_summary.png'))

    with open(os.path.join(out_dir, 'comparison_summary.json'), 'w') as f:
        json.dump({'dataset': args.dataset, 'test_baseline': test_stats, 'models': results}, f, indent=2)
    _write_markdown_table(results, test_stats, os.path.join(out_dir, 'comparison_table.md'))
    print(f'[mem] wrote full comparison report to {out_dir}', flush=True)


if __name__ == '__main__':
    main()
