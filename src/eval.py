"""Paper-aligned evaluation: FID (50k), IS, VLB NLL (bits/dim), DDIM reconstruction MSE, sweep & SLERP."""
import json
import os
import shutil
import tempfile
import time

import numpy as np
from PIL import Image
import torch
import torch.distributed as dist

from src.data import ArrayData, resolve_cache
from src.diffusion import Diffusion
from src.gan import sample_gan, sample_gan_slerp_grid, sample_gan_slerp_line
from src.metrics import (
    compute_l2_memorization,
    compute_mode_coverage_metrics,
    extract_inception_features,
    load_data_u8,
    load_or_extract_real_features,
)
from src.utils import load_ema_model, save_grid


def _save_pngs(array_uint8, folder, start):
    for i, img in enumerate(array_uint8):
        img = img.transpose(1, 2, 0)
        if img.shape[-1] == 1:
            img = np.repeat(img, 3, axis=-1)
        Image.fromarray(img).save(os.path.join(folder, f'{start + i:06d}.png'))


def _export_real_pngs(data, num_real, out_dir, seed=0):
    n = min(num_real, len(data))
    idx = np.sort(np.random.RandomState(seed).permutation(len(data))[:n])
    for start in range(0, len(idx), 1000):
        batch = data.get_batch_uint8(idx[start:start + 1000])
        _save_pngs(batch, out_dir, start)
    return n


def _sample_to_dir(diffusion, model, cfg, num, batch_size, sampler, steps, eta, spacing,
                   out_dir, rank, world, seed=1234, device=None):
    generator = torch.Generator().manual_seed(seed + rank)
    todo = list(range(0, num, batch_size))[rank::world]
    dev = device or next(model.parameters()).device
    t0 = time.time()
    for n, start in enumerate(todo):
        size = min(batch_size, num - start)
        if cfg.model_type == 'ddpm':
            x = diffusion.sample(
                model,
                (size, cfg.channels, cfg.image_size, cfg.image_size),
                sampler=sampler,
                steps=steps,
                eta=eta,
                spacing=spacing,
                generator=generator,
            )
        else:
            x = sample_gan(model, size, cfg.z_dim, dev, rng=generator)
        x_u8 = ((x.clamp(-1.0, 1.0) + 1.0) * 127.5).round().byte().cpu().numpy()
        _save_pngs(x_u8, out_dir, start)
        if (n + 1) % 10 == 0 or (n + 1) == len(todo):
            print(f'[eval rank {rank}] batch {n + 1}/{len(todo)}', flush=True)
    if world > 1:
        dist.barrier()
    return time.time() - t0


def _eval_test_metrics(diffusion, model, cfg, device, cache_dir, nll_num, recon_num,
                       steps, spacing, batch_size):
    """Compute VLB NLL (bits/dim) and DDIM ODE reconstruction MSE on test (or held-out) images."""
    split = 'test' if resolve_cache(cfg, cache_dir, 'test')[0] is not None else 'train'
    data = ArrayData(cfg, batch_size, device, seed=999, cache_dir=cache_dir, split=split)
    max_n = len(data)

    out = {'eval_split': split}
    if recon_num > 0:
        n_rec = min(recon_num, max_n)
        idx = np.arange(n_rec)
        n_rec_batches = (n_rec + batch_size - 1) // batch_size
        print(f'[eval] computing DDIM reconstruction MSE on {n_rec} {split} images...', flush=True)
        total_mse, count = 0.0, 0
        for b_idx, s in enumerate(range(0, n_rec, batch_size), 1):
            arr = data.get_batch_uint8(idx[s:s + batch_size])
            x0 = torch.from_numpy(arr).to(device).float() / 127.5 - 1.0
            mse = diffusion.ddim_reconstruct_mse(model, x0, steps=steps, spacing=spacing)
            total_mse += mse * x0.shape[0]
            count += x0.shape[0]
            print(f'[eval] recon batch {b_idx}/{n_rec_batches}', flush=True)
        out['ddim_recon_mse'] = total_mse / count
        out['ddim_recon_num'] = count

    if nll_num > 0:
        n_nll = min(nll_num, max_n)
        idx = np.arange(n_nll)
        nll_batch = min(batch_size, 16 if cfg.image_size >= 256 else 64)
        n_nll_batches = (n_nll + nll_batch - 1) // nll_batch
        print(f'[eval] computing VLB NLL & rate-distortion on {n_nll} {split} images...', flush=True)
        total_bpd, count = 0.0, 0
        rd_accum = None
        torch.manual_seed(2024)
        for b_idx, s in enumerate(range(0, n_nll, nll_batch), 1):
            arr = data.get_batch_uint8(idx[s:s + nll_batch])
            x0 = torch.from_numpy(arr).to(device).float() / 127.5 - 1.0
            bpd, rd_curve = diffusion.vlb_and_rate_distortion(model, x0, report_every=100)
            bs = x0.shape[0]
            total_bpd += bpd * bs
            if rd_accum is None:
                rd_accum = [
                    {'reverse_step': r['reverse_step'], 'rate_bpd': r['rate_bpd'] * bs,
                     'distortion_rmse': r['distortion_rmse'] * bs}
                    for r in rd_curve
                ]
            else:
                for acc, r in zip(rd_accum, rd_curve):
                    acc['rate_bpd'] += r['rate_bpd'] * bs
                    acc['distortion_rmse'] += r['distortion_rmse'] * bs
            count += bs
            print(f'[eval] VLB batch {b_idx}/{n_nll_batches}', flush=True)
        out['vlb_nll_bpd'] = total_bpd / count
        out['vlb_nll_num'] = count
        if rd_accum:
            for acc in rd_accum:
                acc['rate_bpd'] /= count
                acc['distortion_rmse'] /= count
            out['rate_distortion'] = rd_accum
            out['final_distortion_rmse'] = rd_accum[-1]['distortion_rmse']
    return out


def _eval_mode_and_mem(cfg, fake_dir, train_data, cache_dir, device, mem_num=5000,
                       eval_mode_metrics=True, eval_mem=True):
    """Compute Inception-feature mode coverage & pixel/feature L2 nearest-neighbor memorization."""
    out = {}
    if not eval_mode_metrics and (not eval_mem or mem_num <= 0):
        return out

    feat_train = load_or_extract_real_features(cfg, 'train', cache_dir, train_data, device, max_items=50000)
    feat_gen = extract_inception_features(fake_dir, device)

    if eval_mode_metrics:
        print(f'[eval] computing mode coverage & density/coverage on {len(feat_gen)} samples...', flush=True)
        mode_stats = compute_mode_coverage_metrics(feat_gen, feat_train, device=device)
        out.update(mode_stats)

    if eval_mem and mem_num > 0:
        n_mem = min(mem_num, len(feat_gen))
        max_train_u8 = 10000 if cfg.image_size >= 256 else 50000
        print(f'[eval] computing pixel & feature L2 NN memorization ({n_mem} samples)...', flush=True)
        train_u8 = load_data_u8(train_data, max_items=max_train_u8, seed=0)
        gen_u8 = load_data_u8(fake_dir, max_items=n_mem, seed=0)
        if cfg.channels == 1 and gen_u8.shape[1] == 3:
            gen_u8 = gen_u8[:, :1]
        mem_gen, _ = compute_l2_memorization(
            gen_u8, train_u8, feat_gen=feat_gen[:n_mem], feat_train=feat_train,
            check_hflip=cfg.hflip, device=device,
        )
        for space, stats in mem_gen.items():
            for k, v in stats.items():
                out[f'mem_{space}_{k}'] = v

        if resolve_cache(cfg, cache_dir, 'test')[0] is not None:
            test_data = ArrayData(cfg, 256, device, seed=0, cache_dir=cache_dir, split='test')
            n_test_mem = min(n_mem, len(test_data))
            test_u8 = load_data_u8(test_data, max_items=n_test_mem, seed=0)
            feat_test = load_or_extract_real_features(cfg, 'test', cache_dir, test_data, device)
            mem_test, _ = compute_l2_memorization(
                test_u8, train_u8, feat_gen=feat_test[:n_test_mem], feat_train=feat_train,
                check_hflip=cfg.hflip, device=device,
            )
            for space, stats in mem_test.items():
                out[f'test_baseline_{space}_d1_mean'] = stats['d1_mean']
                out[f'test_baseline_{space}_d1_median'] = stats['d1_median']
                out[f'test_baseline_{space}_d1_p05'] = stats['d1_p05']
                out[f'mem_{space}_delta'] = stats['d1_mean'] - mem_gen[space]['d1_mean']
    return out


def evaluate_checkpoint(
    ckpt_path,
    out_dir='report',
    cache_dir=None,
    work_dir=None,
    num=None,
    num_real=50000,
    batch_size=None,
    sampler='ddim',
    steps=None,
    eta=None,
    spacing=None,
    nll_num=256,
    recon_num=512,
    mem_num=5000,
    eval_test_fid=True,
    eval_prc=True,
    eval_kid=True,
    eval_mode_metrics=True,
    ddim_sweep=False,
    sweep_only=False,
    sweep_num=10000,
    rank=0,
    world=1,
    device=None,
):
    import torch_fidelity

    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, cfg, step = load_ema_model(ckpt_path, device)
    is_ddpm = (cfg.model_type == 'ddpm')
    diffusion = Diffusion(cfg, device) if is_ddpm else None
    if not is_ddpm:
        sampler = cfg.model_type
        nll_num = 0
        recon_num = 0
        ddim_sweep = False
        sweep_only = False

    num = cfg.fid_num if num is None else num
    steps = cfg.ddim_steps if steps is None else steps
    eta = cfg.ddim_eta if eta is None else eta
    spacing = cfg.ddim_spacing if spacing is None else spacing
    if sweep_only:
        ddim_sweep = True
    if batch_size is None:
        batch_size = 32 if cfg.image_size >= 256 else (64 if cfg.image_size >= 64 else 250)

    work = work_dir or os.path.join(
        '/kaggle/temp' if os.path.isdir('/kaggle') else tempfile.gettempdir(), f'eval_{cfg.name}'
    )
    fake_dir = os.path.join(work, 'fake')
    real_dir = os.path.join(work, 'real')
    test_dir = os.path.join(work, 'real_test')
    if rank == 0:
        shutil.rmtree(work, ignore_errors=True)
        os.makedirs(fake_dir)
        os.makedirs(real_dir)
        os.makedirs(test_dir)
        os.makedirs(out_dir, exist_ok=True)
    if world > 1:
        dist.barrier()

    result = None
    if sweep_only:
        if rank == 0:
            train_data = ArrayData(cfg, batch_size, device, seed=0, cache_dir=cache_dir, split='train')
            n_real = _export_real_pngs(train_data, num_real, real_dir)
            print(f'[sweep] exported {n_real} real train images for FID reference', flush=True)
    else:
        if rank == 0:
            desc = f'{sampler}, steps={steps}, eta={eta}, spacing={spacing}' if is_ddpm else f'{cfg.model_type}, z_dim={cfg.z_dim}'
            print(f'[eval] generating {num} samples for {cfg.name} step {step} ({desc})...', flush=True)
        sample_sec = _sample_to_dir(
            diffusion, model, cfg, num, batch_size, sampler, steps, eta, spacing,
            fake_dir, rank, world, device=device,
        )

        if rank == 0:
            train_data = ArrayData(cfg, batch_size, device, seed=0, cache_dir=cache_dir, split='train')
            n_real = _export_real_pngs(train_data, num_real, real_dir)
            print(f'[eval] computing train FID/KID/PRC{"/IS" if cfg.dataset == "cifar10" else ""} '
                  f'({num} fake vs {n_real} real)...', flush=True)
            t_fid = time.time()
            metrics = torch_fidelity.calculate_metrics(
                input1=fake_dir,
                input2=real_dir,
                cuda=device.type == 'cuda',
                fid=True,
                isc=(cfg.dataset == 'cifar10'),
                kid=eval_kid and min(num, n_real) >= 10,
                kid_subset_size=min(1000, num, n_real),
                prc=eval_prc and min(num, n_real) >= 10,
                prc_batch_size=2048,
                save_cpu_ram=True,
                verbose=True,
            )
            print(f'[eval] train metrics done in {time.time() - t_fid:.1f}s', flush=True)
            nfe = (cfg.timesteps if sampler == 'ddpm' else steps) if is_ddpm else 1
            images_seen = step * cfg.batch_size * (1 if is_ddpm else cfg.n_dis)
            result = {
                'run': cfg.name,
                'model_type': cfg.model_type,
                'step': step,
                'images_seen': images_seen,
                'sampler': sampler,
                'nfe': nfe,
                'steps': nfe,
                'ddim_steps': steps if is_ddpm else 1,
                'eta': str(eta) if is_ddpm else 'n/a',
                'spacing': spacing if is_ddpm else 'n/a',
                'num_fake': num,
                'num_real': n_real,
                'sample_seconds': round(sample_sec, 2),
                'samples_per_sec': round(num / max(sample_sec, 1e-6), 2),
                **metrics,
            }

            if eval_test_fid and resolve_cache(cfg, cache_dir, 'test')[0] is not None:
                test_data = ArrayData(cfg, batch_size, device, seed=0, cache_dir=cache_dir, split='test')
                n_test = _export_real_pngs(test_data, min(num_real, len(test_data)), test_dir)
                print(f'[eval] computing test FID/KID/PRC ({num} fake vs {n_test} real test)...', flush=True)
                t_test = time.time()
                test_metrics = torch_fidelity.calculate_metrics(
                    input1=fake_dir,
                    input2=test_dir,
                    cuda=device.type == 'cuda',
                    fid=True,
                    isc=False,
                    kid=eval_kid and min(num, n_test) >= 10,
                    kid_subset_size=min(1000, num, n_test),
                    prc=eval_prc and min(num, n_test) >= 10,
                    prc_batch_size=2048,
                    save_cpu_ram=True,
                    verbose=True,
                )
                result['test_fid'] = test_metrics['frechet_inception_distance']
                if 'kernel_inception_distance_mean' in test_metrics:
                    result['test_kid_mean'] = test_metrics['kernel_inception_distance_mean']
                if 'precision' in test_metrics:
                    result['test_precision'] = test_metrics['precision']
                    result['test_recall'] = test_metrics['recall']
                result['num_test_real'] = n_test
                print(f'[eval] test FID done in {time.time() - t_test:.1f}s: '
                      f'{result["test_fid"]:.4f}', flush=True)

            mode_mem = _eval_mode_and_mem(
                cfg, fake_dir, train_data, cache_dir, device,
                mem_num=mem_num, eval_mode_metrics=eval_mode_metrics, eval_mem=(mem_num > 0),
            )
            result.update(mode_mem)

            if is_ddpm:
                extra = _eval_test_metrics(
                    diffusion, model, cfg, device, cache_dir, nll_num, recon_num, steps, spacing, batch_size
                )
                result.update(extra)

            out_path = os.path.join(out_dir, f'metrics_{cfg.name}_{step}.json')
            with open(out_path, 'w') as f:
                json.dump(result, f, indent=2)
            print(json.dumps(result, indent=2), flush=True)

    if ddim_sweep:
        sweep_results = []
        sweep_configs = [
            (s, e)
            for e in ('0.0', '0.5', '1.0', 'hat')
            for s in (10, 20, 50, 100)
        ]
        for idx, (s_steps, s_eta) in enumerate(sweep_configs, 1):
            s_dir = os.path.join(work, f'sweep_{s_steps}_{s_eta}')
            if rank == 0:
                print(f'[sweep] {idx}/{len(sweep_configs)}: sampling {sweep_num} images '
                      f'(steps={s_steps}, eta={s_eta})...', flush=True)
                shutil.rmtree(s_dir, ignore_errors=True)
                os.makedirs(s_dir)
            if world > 1:
                dist.barrier()
            sec = _sample_to_dir(
                diffusion, model, cfg, sweep_num, batch_size, 'ddim', s_steps, s_eta, spacing,
                s_dir, rank, world
            )
            if rank == 0:
                print(f'[sweep] {idx}/{len(sweep_configs)}: computing FID...', flush=True)
                m = torch_fidelity.calculate_metrics(
                    input1=s_dir, input2=real_dir, cuda=device.type == 'cuda',
                    fid=True, isc=False, verbose=True,
                )
                entry = {
                    'steps': s_steps,
                    'eta': s_eta,
                    'spacing': spacing,
                    'num_fake': sweep_num,
                    'sample_seconds': round(sec, 2),
                    'fid': m['frechet_inception_distance'],
                }
                sweep_results.append(entry)
                shutil.rmtree(s_dir, ignore_errors=True)
                print('[sweep]', json.dumps(entry), flush=True)
        if rank == 0:
            sweep_path = os.path.join(out_dir, f'ddim_sweep_{cfg.name}_{step}.json')
            with open(sweep_path, 'w') as f:
                json.dump(sweep_results, f, indent=2)

    if world > 1:
        dist.barrier()
    return result


def generate_samples(ckpt_path, out_dir='report', num=64, samplers=('ddim', 'ddpm'),
                     steps=None, eta=None, spacing=None, seed=0, include_slerp=True, device=None):
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, cfg, step = load_ema_model(ckpt_path, device)
    os.makedirs(out_dir, exist_ok=True)

    if cfg.model_type != 'ddpm':
        gen = torch.Generator().manual_seed(seed)
        images = sample_gan(model, num, cfg.z_dim, device, rng=gen)
        tag = f'{cfg.name}_{step}_gan'
        save_grid(images, os.path.join(out_dir, f'grid_{tag}.png'))
        print(f'[sample] saved grid_{tag}.png to {out_dir}', flush=True)
        if include_slerp:
            gen = torch.Generator().manual_seed(seed + 1)
            line = sample_gan_slerp_line(model, cfg.z_dim, device, n_pairs=4, n_interp=8, rng=gen)
            save_grid(line, os.path.join(out_dir, f'slerp_line_{cfg.name}_{step}.png'), nrow=8)
            grid = sample_gan_slerp_grid(model, cfg.z_dim, device, size=8, rng=gen)
            save_grid(grid, os.path.join(out_dir, f'slerp_grid_{cfg.name}_{step}.png'), nrow=8)
            print(f'[sample] saved slerp_line and slerp_grid for {cfg.name} to {out_dir}', flush=True)
        return

    diffusion = Diffusion(cfg, device)
    steps = cfg.ddim_steps if steps is None else steps
    eta = cfg.ddim_eta if eta is None else eta
    spacing = cfg.ddim_spacing if spacing is None else spacing
    shape = (num, cfg.channels, cfg.image_size, cfg.image_size)

    for sampler in samplers:
        gen = torch.Generator().manual_seed(seed)
        images, frames = diffusion.sample(
            model, shape, sampler=sampler, steps=steps, eta=eta, spacing=spacing,
            generator=gen, keep=10,
        )
        tag = f'{cfg.name}_{step}_{sampler}'
        save_grid(images, os.path.join(out_dir, f'grid_{tag}.png'))
        rows = min(8, num)
        sequence = torch.stack(frames, dim=1)[:rows].flatten(0, 1)
        save_grid(sequence, os.path.join(out_dir, f'sequence_{tag}.png'), nrow=len(frames))
        print(f'[sample] saved grid_{tag}.png and sequence_{tag}.png to {out_dir}', flush=True)

    if include_slerp:
        gen = torch.Generator().manual_seed(seed + 1)
        s_single = (cfg.channels, cfg.image_size, cfg.image_size)
        line = diffusion.sample_slerp_line(
            model, s_single, n_pairs=4, n_interp=8, steps=steps, spacing=spacing, generator=gen
        )
        save_grid(line, os.path.join(out_dir, f'slerp_line_{cfg.name}_{step}.png'), nrow=8)
        grid = diffusion.sample_slerp_grid(
            model, s_single, size=8, steps=steps, spacing=spacing, generator=gen
        )
        save_grid(grid, os.path.join(out_dir, f'slerp_grid_{cfg.name}_{step}.png'), nrow=8)
        print(f'[sample] saved slerp_line and slerp_grid for {cfg.name} to {out_dir}', flush=True)
