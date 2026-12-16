"""Mode-collapse diagnostics and pixel/feature L2 nearest-neighbor memorization metrics."""
import glob
import math
import os

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


def _load_dir_u8(folder, max_items=None, seed=0):
    exts = ('.png', '.jpg', '.jpeg', '.webp')
    files = sorted(
        p for p in glob.glob(os.path.join(folder, '*')) if os.path.splitext(p)[1].lower() in exts
    )
    if not files:
        raise FileNotFoundError(f'No images found in {folder}')
    if max_items is not None and len(files) > max_items:
        idx = np.sort(np.random.RandomState(seed).permutation(len(files))[:max_items])
        files = [files[i] for i in idx]
    imgs = []
    for p in files:
        with Image.open(p) as im:
            arr = np.asarray(im.convert('RGB'), dtype=np.uint8).transpose(2, 0, 1)
            imgs.append(arr)
    return torch.from_numpy(np.stack(imgs, axis=0))


def load_data_u8(data, max_items=None, seed=0):
    """Load up to max_items uint8 CHW images from ArrayData or an image folder."""
    if isinstance(data, str):
        return _load_dir_u8(data, max_items=max_items, seed=seed)
    n = len(data) if max_items is None else min(len(data), max_items)
    if max_items is not None and len(data) > max_items:
        idx = np.sort(np.random.RandomState(seed).permutation(len(data))[:n])
    else:
        idx = np.arange(n)
    chunks = [torch.from_numpy(np.array(data.get_batch_uint8(idx[s:s + 2000]))) for s in range(0, len(idx), 2000)]
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def extract_inception_features(images_or_dir, device, batch_size=256, max_items=None, seed=0):
    """Extract Inception-V3 pool3 (2048-d) features matching torch-fidelity."""
    from torch_fidelity.utils import create_feature_extractor

    if isinstance(images_or_dir, str):
        images_u8 = _load_dir_u8(images_or_dir, max_items=max_items, seed=seed)
    else:
        images_u8 = images_or_dir
        if max_items is not None and len(images_u8) > max_items:
            images_u8 = images_u8[:max_items]

    fe = create_feature_extractor('inception-v3-compat', ['2048'], cuda=(device.type == 'cuda'), verbose=False)
    fe = fe.to(device).eval()

    feats = []
    for s in range(0, len(images_u8), batch_size):
        batch = images_u8[s:s + batch_size]
        if batch.shape[1] == 1:
            batch = batch.repeat(1, 3, 1, 1)
        batch = batch.to(device, non_blocking=True)
        out = fe(batch)[0].detach().cpu().float()
        feats.append(out)
    return torch.cat(feats, dim=0)


def load_or_extract_real_features(cfg, split, cache_dir, data, device, max_items=None, batch_size=256):
    """Cache Inception-V3 2048-d real features alongside dataset cache for fast reuse."""
    n = len(data) if max_items is None else min(len(data), max_items)
    feat_path = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        feat_path = os.path.join(cache_dir, f'{cfg.dataset}_{cfg.image_size}_{split}_{n}_inc2048.pt')
        if os.path.exists(feat_path):
            return torch.load(feat_path, map_location='cpu')

    imgs_u8 = load_data_u8(data, max_items=n, seed=0)
    feats = extract_inception_features(imgs_u8, device, batch_size=batch_size)
    if feat_path:
        tmp = feat_path + '.tmp'
        torch.save(feats, tmp)
        os.replace(tmp, feat_path)
    return feats


@torch.no_grad()
def _batched_knn_radii(features, k, batch_size=2048, device=None):
    dev = device or features.device
    f_all = features.to(dev)
    radii = []
    for s in range(0, len(f_all), batch_size):
        d = torch.cdist(f_all[s:s + batch_size], f_all, p=2)
        radii.append(d.kthvalue(k + 1, dim=1).values.cpu())
    return torch.cat(radii, dim=0)


@torch.no_grad()
def compute_density_coverage(feat_gen, feat_real, k=5, batch_size=2048, device=None):
    """Naeem et al. (ICML 2020) Density & Coverage on 2048-d Inception features."""
    dev = device or (torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'))
    real_radii = _batched_knn_radii(feat_real, k=k, batch_size=batch_size, device=dev).to(dev)
    fg = feat_gen.to(dev)
    fr = feat_real.to(dev)

    density_sum = 0.0
    covered = torch.zeros(len(fr), dtype=torch.bool, device=dev)
    for s in range(0, len(fg), batch_size):
        d = torch.cdist(fg[s:s + batch_size], fr, p=2)  # (B_gen, N_real)
        inside = d <= real_radii[None, :]
        density_sum += inside.float().sum().item()
        covered |= inside.any(dim=0)

    density = density_sum / (max(len(fg), 1) * float(k))
    coverage = covered.float().mean().item()
    return {'density': float(density), 'coverage': float(coverage)}


@torch.no_grad()
def _kmeans_assign(feat_real, feat_gen, k, n_iters=25, seed=42, device=None):
    dev = device or (torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'))
    fr = feat_real.to(dev)
    fg = feat_gen.to(dev)
    rng = torch.Generator(device='cpu').manual_seed(seed)
    perm = torch.randperm(len(fr), generator=rng)[:k]
    centers = fr[perm].clone()

    for _ in range(n_iters):
        assigns = []
        for s in range(0, len(fr), 4096):
            assigns.append(torch.cdist(fr[s:s + 4096], centers, p=2).argmin(dim=1))
        idx = torch.cat(assigns, dim=0)
        new_centers = torch.zeros_like(centers)
        counts = torch.bincount(idx, minlength=k).float().clamp_min(1.0)
        new_centers.index_add_(0, idx, fr)
        centers = new_centers / counts[:, None]

    def _counts(feats):
        out = []
        for s in range(0, len(feats), 4096):
            out.append(torch.cdist(feats[s:s + 4096], centers, p=2).argmin(dim=1))
        a = torch.cat(out, dim=0)
        return torch.bincount(a, minlength=k).cpu().float()

    return _counts(fr), _counts(fg)


@torch.no_grad()
def compute_mode_coverage_metrics(feat_gen, feat_real, clusters=(20, 100), diversity_n=5000,
                                  seed=42, device=None):
    """Classifier-free mode-collapse diagnostics: Density/Coverage, K-mode coverage/entropy/KL, diversity."""
    dev = device or (torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'))
    out = compute_density_coverage(feat_gen, feat_real, k=5, device=dev)

    for k in clusters:
        if len(feat_real) < k:
            continue
        c_real, c_gen = _kmeans_assign(feat_real, feat_gen, k=k, seed=seed, device=dev)
        p_real = (c_real / c_real.sum().clamp_min(1.0)).clamp_min(1e-8)
        p_gen_raw = c_gen / c_gen.sum().clamp_min(1.0)
        p_gen = p_gen_raw.clamp_min(1e-8)

        modes_covered = float((c_gen > 0).float().mean().item())
        entropy = float(-(p_gen_raw[p_gen_raw > 0] * p_gen_raw[p_gen_raw > 0].log()).sum().item())
        entropy_norm = entropy / math.log(k)
        kl = float((p_gen * (p_gen.log() - p_real.log())).sum().item())
        out[f'modes_covered_{k}'] = modes_covered
        out[f'mode_entropy_norm_{k}'] = entropy_norm
        out[f'mode_kl_{k}'] = kl

    n_div = min(diversity_n, len(feat_gen), len(feat_real))
    if n_div >= 2:
        fg_sub = feat_gen[:n_div].to(dev)
        fr_sub = feat_real[:n_div].to(dev)
        d_gen = torch.cdist(fg_sub, fg_sub, p=2)
        d_real = torch.cdist(fr_sub, fr_sub, p=2)
        mask = ~torch.eye(n_div, dtype=torch.bool, device=dev)
        pw_gen = float(d_gen[mask].mean().item())
        pw_real = float(d_real[mask].mean().item())
        out['feat_pairwise_l2_gen'] = pw_gen
        out['feat_pairwise_l2_real'] = pw_real
        out['feat_diversity_ratio'] = pw_gen / max(pw_real, 1e-8)

        std_gen = float(fg_sub.std(dim=0).sum().item())
        std_real = float(fr_sub.std(dim=0).sum().item())
        out['feat_std_ratio'] = std_gen / max(std_real, 1e-8)
    return out


def _summarize_nn(d1, d2, dim=None):
    ratio = d1 / d2.clamp_min(1e-8)
    stats = {
        'd1_mean': float(d1.mean().item()),
        'd1_median': float(d1.median().item()),
        'd1_p05': float(torch.quantile(d1, 0.05).item()),
        'd1_p01': float(torch.quantile(d1, 0.01).item()),
        'd1_min': float(d1.min().item()),
        'ratio_mean': float(ratio.mean().item()),
        'ratio_lt_0_7': float((ratio < 0.7).float().mean().item()),
        'ratio_lt_0_5': float((ratio < 0.5).float().mean().item()),
    }
    if dim is not None:
        scale = math.sqrt(dim)
        stats['rms_d1_mean'] = stats['d1_mean'] / scale
        stats['rms_d1_median'] = stats['d1_median'] / scale
        stats['rms_d1_p05'] = stats['d1_p05'] / scale
    return stats


@torch.no_grad()
def _top2_cdist(query, ref, ref_flip=None, batch_size=256, device=None):
    dev = device or (torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'))
    r = ref.to(dev)
    rf = ref_flip.to(dev) if ref_flip is not None else None

    d1_all, d2_all, idx_all, flip_all = [], [], [], []
    for s in range(0, len(query), batch_size):
        q = query[s:s + batch_size].to(dev)
        dist = torch.cdist(q, r, p=2, compute_mode='donot_use_mm_for_euclid_dist')
        if rf is not None:
            dist_f = torch.cdist(q, rf, p=2, compute_mode='donot_use_mm_for_euclid_dist')
            use_flip = dist_f < dist
            dist = torch.minimum(dist, dist_f)
            vals, inds = dist.topk(2, dim=1, largest=False)
            flipped = torch.gather(use_flip, 1, inds[:, :1]).squeeze(1)
            flip_all.append(flipped.cpu())
        else:
            vals, inds = dist.topk(2, dim=1, largest=False)
            flip_all.append(torch.zeros(len(q), dtype=torch.bool))
        d1_all.append(vals[:, 0].cpu())
        d2_all.append(vals[:, 1].cpu())
        idx_all.append(inds[:, 0].cpu())

    return (
        torch.cat(d1_all),
        torch.cat(d2_all),
        torch.cat(idx_all),
        torch.cat(flip_all),
    )


@torch.no_grad()
def _topk_indices(query, ref, k=5, ref_flip=None, batch_size=64, device=None):
    dev = device or (torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'))
    r = ref.to(dev)
    rf = ref_flip.to(dev) if ref_flip is not None else None
    inds_all, dists_all, flips_all = [], [], []
    for s in range(0, len(query), batch_size):
        q = query[s:s + batch_size].to(dev)
        dist = torch.cdist(q, r, p=2, compute_mode='donot_use_mm_for_euclid_dist')
        if rf is not None:
            dist_f = torch.cdist(q, rf, p=2, compute_mode='donot_use_mm_for_euclid_dist')
            use_flip = dist_f < dist
            dist = torch.minimum(dist, dist_f)
            vals, inds = dist.topk(k, dim=1, largest=False)
            flips = torch.gather(use_flip, 1, inds)
        else:
            vals, inds = dist.topk(k, dim=1, largest=False)
            flips = torch.zeros_like(inds, dtype=torch.bool)
        dists_all.append(vals.cpu())
        inds_all.append(inds.cpu())
        flips_all.append(flips.cpu())
    return torch.cat(dists_all), torch.cat(inds_all), torch.cat(flips_all)


@torch.no_grad()
def _top2_cdist_u8(query_u8, ref_u8, check_hflip=False, q_batch=128, r_batch=4096, device=None):
    """Memory-safe exact L2 top-2 over uint8 images in [0, 1]^D without materializing full float32 ref."""
    dev = device or (torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'))
    d1_all, d2_all, idx_all, flip_all = [], [], [], []
    for qs in range(0, len(query_u8), q_batch):
        q = query_u8[qs:qs + q_batch].to(dev).float().div(255.0).flatten(1)
        best_d = torch.full((len(q), 2), float('inf'), device=dev)
        best_i = torch.zeros((len(q), 2), dtype=torch.long, device=dev)
        best_f = torch.zeros((len(q), 2), dtype=torch.bool, device=dev)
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
            vals, inds = dist.topk(min(2, dist.shape[1]), dim=1, largest=False)
            flips = torch.gather(use_flip, 1, inds)
            inds = inds + rs

            cand_d = torch.cat([best_d, vals], dim=1)
            cand_i = torch.cat([best_i, inds], dim=1)
            cand_f = torch.cat([best_f, flips], dim=1)
            top_d, top_pos = cand_d.topk(2, dim=1, largest=False)
            best_d = top_d
            best_i = torch.gather(cand_i, 1, top_pos)
            best_f = torch.gather(cand_f, 1, top_pos)

        d1_all.append(best_d[:, 0].cpu())
        d2_all.append(best_d[:, 1].cpu())
        idx_all.append(best_i[:, 0].cpu())
        flip_all.append(best_f[:, 0].cpu())
    return torch.cat(d1_all), torch.cat(d2_all), torch.cat(idx_all), torch.cat(flip_all)


@torch.no_grad()
def compute_l2_memorization(gen_u8, train_u8, feat_gen=None, feat_train=None,
                            check_hflip=False, batch_size=128, device=None):
    """Compute pixel-space [0,1] and optional Inception feature-space L2 1-NN / 2-NN stats."""
    dev = device or (torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'))
    dim = gen_u8.shape[1] * gen_u8.shape[2] * gen_u8.shape[3]
    r_batch = 1024 if dim > 20000 else 4096

    px_d1, px_d2, px_idx, px_flip = _top2_cdist_u8(
        gen_u8, train_u8, check_hflip=check_hflip, q_batch=batch_size, r_batch=r_batch, device=dev
    )
    summary = {'pixel': _summarize_nn(px_d1, px_d2, dim=dim)}
    arrays = {
        'pixel_d1': px_d1,
        'pixel_d2': px_d2,
        'pixel_nn_idx': px_idx,
        'pixel_nn_flip': px_flip,
    }

    if feat_gen is not None and feat_train is not None:
        ft_d1, ft_d2, ft_idx, _ = _top2_cdist(
            feat_gen, feat_train, ref_flip=None, batch_size=max(batch_size, 512), device=dev
        )
        summary['feature'] = _summarize_nn(ft_d1, ft_d2)
        arrays.update({'feat_d1': ft_d1, 'feat_d2': ft_d2, 'feat_nn_idx': ft_idx})

    return summary, arrays
