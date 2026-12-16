"""Unified end-to-end entrypoint: prepare data -> train -> sample (DDIM/DDPM/SLERP) -> evaluate.

    python run.py --run cifar10
    torchrun --standalone --nproc_per_node=2 run.py --run cifar10
    python run.py --run cifar10 --stage eval --ckpt runs/cifar10/latest.pt --ddim-sweep
"""
import argparse
from contextlib import nullcontext
import copy
import csv
import glob
import math
import os
import shutil
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from src.config import PRESETS, get_config
from src.data import ArrayData, prepare
from src.diffusion import Diffusion
from src.eval import evaluate_checkpoint, generate_samples
from src.network import UNet
from src.utils import (
    cleanup_distributed,
    find_checkpoint,
    save_atomic,
    save_grid,
    setup_distributed,
    update_ema,
)

RESUMABLE_CHANGES = {'total_steps', 'ddim_steps', 'ddim_spacing', 'ddim_eta', 'fid_num'}


def copy_history(src_dir, run_dir):
    if src_dir == os.path.abspath(run_dir):
        return
    for pattern in ('log.csv', 'ema_*.pt', os.path.join('samples', '*.png'), os.path.join('report', '**')):
        for path in glob.glob(os.path.join(src_dir, pattern), recursive=True):
            if os.path.isdir(path):
                continue
            target = os.path.join(run_dir, os.path.relpath(path, src_dir))
            if not os.path.exists(target):
                os.makedirs(os.path.dirname(target), exist_ok=True)
                shutil.copyfile(path, target)


def resolve_eval_checkpoint(ckpt_arg, run_name, out_dir):
    if ckpt_arg:
        return ckpt_arg
    ckpt = find_checkpoint(run_name, out_dir)
    if ckpt:
        return ckpt
    emas = glob.glob(os.path.join(out_dir, run_name, 'ema_*.pt'))
    for depth in range(1, 5):
        emas += glob.glob(os.path.join('/kaggle/input', *['*'] * depth, run_name, 'ema_*.pt'))
    if emas:
        return max(emas, key=lambda p: int(os.path.basename(p)[4:-3]))
    return os.path.join(out_dir, run_name, 'latest.pt')


def parse_args():
    p = argparse.ArgumentParser(description='DDPM reproduction with DDIM evaluation')
    p.add_argument('--run', required=True, choices=list(PRESETS))
    p.add_argument('--stage', default='all', choices=['all', 'prepare', 'train', 'eval', 'sample'])
    p.add_argument('--out', default='runs', help='runs root folder')
    p.add_argument('--cache-dir')
    p.add_argument('--source', help='optional local dataset folder')
    p.add_argument('--ckpt', help='checkpoint path for eval/sample (default: <out>/<run>/latest.pt)')
    p.add_argument('--resume', default='auto', help="'auto', 'none', or path to latest.pt")
    p.add_argument('--require-resume', action='store_true')

    # Paper preset overrides
    p.add_argument('--max-hours', type=float, default=0.0, help='0 = run until total_steps')
    p.add_argument('--total-steps', type=int)
    p.add_argument('--batch-size', type=int)
    p.add_argument('--micro-batch', type=int, default=0, help='max samples per forward pass (0=auto)')
    p.add_argument('--base-ch', type=int)
    p.add_argument('--ch-mults', help='comma-separated channel multipliers, e.g. 1,2,2,2')
    p.add_argument('--num-heads', type=int)
    p.add_argument('--schedule', choices=['linear', 'cosine'], help='noise schedule override')
    p.add_argument('--name', help='optional run folder name override')
    p.add_argument('--lr', type=float)
    p.add_argument('--max-images', type=int)
    p.add_argument('--compile', action='store_true')

    # Logging & checkpoint cadence
    p.add_argument('--log-every', type=int, default=200)
    p.add_argument('--sample-every', type=int, default=5000)
    p.add_argument('--save-minutes', type=float, default=30)
    p.add_argument('--milestone-every', type=int, default=25000)

    # Evaluation & sampling overrides (defaults come from paper preset)
    p.add_argument('--eval-out', help='report output dir (default: <out>/<run>/report)')
    p.add_argument('--num', type=int, help='generated samples for FID/IS (default: cfg.fid_num=50000)')
    p.add_argument('--num-real', type=int, default=50000)
    p.add_argument('--eval-batch', type=int, help='batch size during sampling/eval')
    p.add_argument('--sampler', default='ddim', choices=['ddim', 'ddpm'])
    p.add_argument('--steps', type=int, help='DDIM sampling steps (default: cfg.ddim_steps)')
    p.add_argument('--eta', help="DDIM eta float or 'hat' (default: cfg.ddim_eta)")
    p.add_argument('--spacing', choices=['linear', 'quad', 'uniform'], help='DDIM tau spacing')
    p.add_argument('--nll-num', type=int, default=256, help='test images for VLB bits/dim (0=skip)')
    p.add_argument('--recon-num', type=int, default=512, help='test images for DDIM recon MSE (0=skip)')
    p.add_argument('--ddim-sweep', action='store_true', help='run DDIM (eta, S) comparison table')
    p.add_argument('--sweep-only', action='store_true', help='run only the DDIM sweep without main eval')
    p.add_argument('--sweep-num', type=int, default=10000)
    p.add_argument('--no-slerp', action='store_true')
    p.add_argument('--seed', type=int, default=0)
    return p.parse_args()


def train_stage(args, cfg, rank, world, device):
    main_proc = rank == 0
    run_dir = os.path.join(args.out, cfg.name)
    if main_proc:
        os.makedirs(os.path.join(run_dir, 'samples'), exist_ok=True)

    def log(msg):
        if main_proc:
            print(msg, flush=True)

    torch.manual_seed(cfg.seed)
    model = UNet(cfg).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, fused=device.type == 'cuda')
    bf16 = device.type == 'cuda' and torch.cuda.get_device_capability()[0] >= 8
    amp_dtype = torch.bfloat16 if bf16 else torch.float16
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda' and not bf16)

    start_step = 0
    resume = find_checkpoint(cfg.name, args.out) if args.resume == 'auto' else (
        None if args.resume == 'none' else args.resume
    )
    if resume:
        ckpt = torch.load(resume, map_location='cpu')
        current = cfg.to_dict()
        changed = {
            k: (v, current.get(k))
            for k, v in ckpt['config'].items()
            if k not in RESUMABLE_CHANGES and current.get(k) != v
        }
        if changed:
            raise ValueError(f'checkpoint config differs from this run (old, new): {changed}')
        model.load_state_dict(ckpt['model'])
        ema.load_state_dict(ckpt['ema'])
        for group in ckpt['optimizer']['param_groups']:
            group['fused'] = device.type == 'cuda'
        optimizer.load_state_dict(ckpt['optimizer'])
        if ckpt.get('scaler') and scaler.is_enabled():
            scaler.load_state_dict(ckpt['scaler'])
        start_step = ckpt['step']
        log(f'[*] resumed {resume} at step {start_step}')
        if main_proc:
            copy_history(os.path.dirname(os.path.abspath(resume)), run_dir)
        del ckpt
    elif args.require_resume:
        raise FileNotFoundError(f"no checkpoint for '{cfg.name}'. Attach previous output or check --out.")
    else:
        log('[*] starting from scratch')

    if start_step >= cfg.total_steps:
        if world > 1:
            dist.barrier()
        log(f'[*] already reached {start_step}/{cfg.total_steps} steps; skipping training')
        return resume or os.path.join(run_dir, 'latest.pt')

    net = DDP(model, device_ids=[device.index] if device.type == 'cuda' else None) if world > 1 else model
    if args.compile:
        net = torch.compile(net)
    diffusion = Diffusion(cfg, device)
    assert cfg.batch_size % world == 0, 'batch_size must be divisible by the number of GPUs'
    per_gpu = cfg.batch_size // world
    auto_cap = 16 if cfg.image_size >= 256 else per_gpu
    cap = args.micro_batch if args.micro_batch > 0 else auto_cap
    accum = 1
    if cap < per_gpu:
        for a in range(math.ceil(per_gpu / cap), per_gpu + 1):
            if per_gpu % a == 0:
                accum = a
                break
    micro_batch = per_gpu // accum

    seed = cfg.seed + 1000 * start_step + rank
    torch.manual_seed(seed)
    data = ArrayData(cfg, micro_batch, device, seed, args.cache_dir, split='train')
    n_params = sum(p.numel() for p in model.parameters())
    log(f'[*] {cfg.name}: {n_params / 1e6:.2f}M params | {len(data)} images | '
        f'{world} x {device.type} | batch {cfg.batch_size} '
        f'(micro {micro_batch} x accum {accum}) | target {cfg.total_steps} steps')

    def save(step, milestone=False):
        if not main_proc:
            return
        save_atomic({
            'step': step, 'config': cfg.to_dict(), 'model': model.state_dict(),
            'ema': ema.state_dict(), 'optimizer': optimizer.state_dict(), 'scaler': scaler.state_dict(),
        }, os.path.join(run_dir, 'latest.pt'))
        if milestone:
            save_atomic({'step': step, 'config': cfg.to_dict(), 'ema': ema.state_dict()},
                        os.path.join(run_dir, f'ema_{step:07d}.pt'))

    def sample_preview(step):
        if not main_proc:
            return
        gen = torch.Generator().manual_seed(0)
        n_grid = 16 if cfg.image_size >= 256 else 64
        nrow = 4 if cfg.image_size >= 256 else 8
        images = diffusion.sample(
            ema, (n_grid, cfg.channels, cfg.image_size, cfg.image_size),
            sampler='ddim', steps=50, eta=0.0, spacing=cfg.ddim_spacing, generator=gen,
        )
        save_grid(images, os.path.join(run_dir, 'samples', f'step_{step:07d}.png'), nrow=nrow)

    log_path = os.path.join(run_dir, 'log.csv')
    if main_proc and not os.path.exists(log_path):
        with open(log_path, 'w', newline='') as f:
            csv.writer(f).writerow(['step', 'loss', 'steps_per_sec'])

    start = last_log = last_save = time.time()
    last_log_step = step = start_step
    loss_sum = torch.zeros((), device=device)
    stop = torch.zeros((), device=device)
    max_hours = args.max_hours if args.max_hours > 0 else float('inf')
    model.train()

    while step < cfg.total_steps:
        lr = cfg.lr * min(1.0, (step + 1) / cfg.warmup_steps)
        for group in optimizer.param_groups:
            group['lr'] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = torch.zeros((), device=device)
        for acc_i in range(accum):
            x = data.next()
            sync_ctx = net.no_sync() if (world > 1 and acc_i < accum - 1) else nullcontext()
            with sync_ctx:
                with torch.autocast(device.type, dtype=amp_dtype, enabled=device.type == 'cuda'):
                    loss = diffusion.loss(net, x) / accum
                scaler.scale(loss).backward()
            step_loss += loss.detach()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        step += 1
        update_ema(ema, model, min(cfg.ema_decay, (1 + step) / (10 + step)))
        loss_sum += step_loss

        if step % args.log_every == 0 or step == cfg.total_steps:
            now = time.time()
            n = step - last_log_step
            speed = n / max(now - last_log, 1e-6)
            mean_loss = (loss_sum / n).item()
            hours = (now - start) / 3600
            eta_info = '' if max_hours == float('inf') else (
                f' | est step {min(cfg.total_steps, step + int((max_hours - hours) * 3600 * speed))}'
            )
            log(f'step {step} | loss {mean_loss:.4f} | {speed:.2f} it/s '
                f'({speed * cfg.batch_size:.0f} img/s) | {hours:.2f}h{eta_info}')
            if main_proc:
                with open(log_path, 'a', newline='') as f:
                    csv.writer(f).writerow([step, f'{mean_loss:.6f}', f'{speed:.3f}'])
            if not torch.isfinite(torch.tensor(mean_loss)):
                raise RuntimeError(f'loss is {mean_loss} at step {step}; aborting without overwrite')
            loss_sum.zero_()
            last_log, last_log_step = now, step

        if step % args.milestone_every == 0:
            save(step, milestone=True)
            last_save = time.time()
        elif time.time() - last_save > args.save_minutes * 60:
            save(step)
            last_save = time.time()

        if step % args.sample_every == 0:
            sample_preview(step)

        if max_hours != float('inf') and step % 20 == 0:
            stop.fill_(float(main_proc and (time.time() - start) / 3600 >= max_hours))
            if world > 1:
                dist.broadcast(stop, 0)
            if stop.item():
                log(f'[*] time limit reached at step {step}')
                break

    save(step, milestone=True)
    sample_preview(step)
    if world > 1:
        dist.barrier()
    log(f'[*] training finished at step {step}/{cfg.total_steps}. Output in {run_dir}')
    return os.path.join(run_dir, 'latest.pt')


def _parse_ch_mults(spec):
    if spec is None:
        return None
    parts = [int(x) for x in spec.replace('(', '').replace(')', '').replace(' ', ',').split(',') if x]
    if not parts:
        raise ValueError(f'Invalid --ch-mults: {spec}')
    return tuple(parts)


def main():
    args = parse_args()
    base_cfg = get_config(args.run)
    run_name = args.name or (
        f'{base_cfg.name}_{args.schedule}'
        if (args.schedule and args.schedule != base_cfg.schedule)
        else None
    )
    spacing = args.spacing
    if spacing is None and args.schedule == 'cosine' and base_cfg.ddim_spacing == 'quad':
        spacing = 'linear'
    cfg = get_config(
        args.run,
        name=run_name,
        schedule=args.schedule,
        total_steps=args.total_steps,
        batch_size=args.batch_size,
        base_ch=args.base_ch,
        ch_mults=_parse_ch_mults(args.ch_mults),
        num_heads=args.num_heads,
        lr=args.lr,
        max_images=args.max_images,
        ddim_steps=args.steps,
        ddim_spacing=spacing,
        ddim_eta=args.eta,
        fid_num=args.num,
    )
    rank, world, device = setup_distributed()
    run_dir = os.path.join(args.out, cfg.name)
    eval_out = args.eval_out or os.path.join(run_dir, 'report')

    if args.stage in ('all', 'prepare'):
        if rank == 0:
            prepare(cfg, args.source, args.cache_dir)
        if world > 1:
            dist.barrier()

    ckpt = args.ckpt or os.path.join(run_dir, 'latest.pt')
    if args.stage in ('all', 'train'):
        ckpt = train_stage(args, cfg, rank, world, device)
    elif args.stage in ('sample', 'eval'):
        ckpt = resolve_eval_checkpoint(args.ckpt, cfg.name, args.out)

    if args.stage in ('all', 'sample'):
        if rank == 0:
            samplers = ('ddim', 'ddpm') if args.stage == 'all' else (args.sampler,)
            n_grid = 16 if cfg.image_size >= 256 else 64
            generate_samples(
                ckpt,
                out_dir=eval_out,
                num=n_grid,
                samplers=samplers,
                steps=args.steps,
                eta=args.eta,
                spacing=args.spacing,
                seed=args.seed,
                include_slerp=not args.no_slerp,
                device=device,
            )
        if world > 1:
            dist.barrier()

    if args.stage in ('all', 'eval'):
        final_out = os.path.join(eval_out, 'final') if args.stage == 'all' else eval_out
        evaluate_checkpoint(
            ckpt,
            out_dir=final_out,
            cache_dir=args.cache_dir,
            num=args.num,
            num_real=args.num_real,
            batch_size=args.eval_batch,
            sampler=args.sampler,
            steps=args.steps,
            eta=args.eta,
            spacing=args.spacing,
            nll_num=args.nll_num,
            recon_num=args.recon_num,
            ddim_sweep=args.ddim_sweep or args.sweep_only,
            sweep_only=args.sweep_only,
            sweep_num=args.sweep_num,
            rank=rank,
            world=world,
            device=device,
        )

    cleanup_distributed()


if __name__ == '__main__':
    main()
