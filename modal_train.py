"""End-to-end DDPM/DDIM & GAN training and evaluation on Modal GPUs.

    modal run --detach modal_train.py::main --run cifar10
    modal run --detach modal_train.py::main --run cifar10_sngan
    modal run --detach modal_train.py::main --run cifar10_dcgan
    modal run --detach modal_train.py::main --run cifar10_sngan --resume --hours 4
    DDPM_GPU=L40S modal run --detach modal_train.py::main --run cifar10_sngan
    modal run --detach modal_train.py::main --run cifar10 --eval-only --ddim-sweep
    modal run modal_train.py::compare --runs cifar10,cifar10_cosine,cifar10_sngan,cifar10_dcgan
"""
import glob
import json
import os
import subprocess
import sys
import threading
import time

import modal

GPU = os.environ.get('DDPM_GPU', 'L4')
CODE = '/root/ddpm'

app = modal.App('ddpm')
volume = modal.Volume.from_name('ddpm-runs', create_if_missing=True)

image = modal.Image.debian_slim(python_version='3.11').pip_install(
    'torch', 'torchvision', 'numpy', 'pillow', 'matplotlib', 'torch-fidelity', 'datasets'
)
image = image.add_local_dir('src', f'{CODE}/src', ignore=['**/__pycache__'])
image = image.add_local_dir('tools', f'{CODE}/tools', ignore=['**/__pycache__'])
image = image.add_local_file('run.py', f'{CODE}/run.py')


def pipeline(run, run_name, hours, batch_size, lr, total_steps, base_ch, ch_mults, num_heads,
             schedule, max_images, fid_num, ddim_sweep, eval_only, out, cache, code,
             commit=lambda: None, gpus=1, compile=False, clock_token=''):
    run_dir = os.path.join(out, run_name)
    os.makedirs(run_dir, exist_ok=True)
    sched_args = ['--schedule', schedule] if schedule else []

    def sh(stage, *args, parallel=False):
        launch = [sys.executable]
        if parallel and gpus > 1:
            launch += ['-m', 'torch.distributed.run', '--standalone', f'--nproc_per_node={gpus}']
        cmd = [*launch, 'run.py', '--run', run, '--stage', stage, *sched_args, *map(str, args)]
        print('$', ' '.join(cmd), flush=True)
        subprocess.run(cmd, cwd=code, check=True)

    prep_args = ['--cache-dir', cache]
    if max_images:
        prep_args += ['--max-images', max_images]
    sh('prepare', *prep_args)
    commit()

    if not eval_only:
        start_file = os.path.join(run_dir, 'started.json')
        token_file = os.path.join(run_dir, 'clock_token.txt')
        if clock_token and (not os.path.exists(token_file) or open(token_file).read() != clock_token):
            if os.path.exists(start_file):
                os.remove(start_file)
            with open(token_file, 'w') as f:
                f.write(clock_token)
        if not os.path.exists(start_file):
            with open(start_file, 'w') as f:
                json.dump({'time': time.time()}, f)
        with open(start_file) as f:
            remaining = hours - (time.time() - json.load(f)['time']) / 3600

        if remaining > 0.01 or not os.path.exists(os.path.join(run_dir, 'latest.pt')):
            extra = ['--out', out, '--cache-dir', cache, '--max-hours', max(remaining, 0.01),
                     '--batch-size', batch_size, '--lr', lr]
            if total_steps:
                extra += ['--total-steps', total_steps]
            if base_ch:
                extra += ['--base-ch', base_ch]
            if ch_mults:
                extra += ['--ch-mults', ch_mults]
            if num_heads:
                extra += ['--num-heads', num_heads]
            if max_images:
                extra += ['--max-images', max_images]
            if compile:
                extra.append('--compile')
            sh('train', *extra, parallel=True)
            commit()

    import torch

    latest = os.path.join(run_dir, 'latest.pt')
    if not os.path.exists(latest):
        emas = sorted(glob.glob(os.path.join(run_dir, 'ema_*.pt')))
        if not emas:
            raise FileNotFoundError(f'no latest.pt or ema_*.pt found in {run_dir}')
        latest = emas[-1]
    final_step = int(torch.load(latest, map_location='cpu', mmap=True)['step'])

    report = os.path.join(run_dir, 'report')
    if not glob.glob(os.path.join(report, f'grid_{run_name}_{final_step}_*.png')):
        sh('sample', '--ckpt', latest, '--eval-out', report)
        commit()
    else:
        print(f'[*] sample grids for step {final_step} already exist; skipping', flush=True)

    final_dir = os.path.join(report, 'final')
    if not os.path.exists(os.path.join(final_dir, f'metrics_{run_name}_{final_step}.json')):
        eval_args = ['--ckpt', latest, '--cache-dir', cache, '--eval-out', final_dir]
        if fid_num:
            eval_args += ['--num', fid_num]
        sh('eval', *eval_args, parallel=True)
        commit()
    else:
        print(f'[*] final eval for step {final_step} already exists; skipping', flush=True)

    # Optional FID/Precision/Recall curve across saved milestones (10k samples each)
    snapshots = sorted(glob.glob(os.path.join(run_dir, 'ema_*.pt')))
    picks = {round(i * (len(snapshots) - 1) / 4) for i in range(5)} if snapshots else set()
    for i in sorted(picks):
        step = int(os.path.basename(snapshots[i])[4:-3])
        curve_dir = os.path.join(report, 'curve')
        if not os.path.exists(os.path.join(curve_dir, f'metrics_{run_name}_{step}.json')):
            sh('eval', '--ckpt', snapshots[i], '--cache-dir', cache, '--eval-out', curve_dir,
               '--num', 10000, '--nll-num', 0, '--recon-num', 0, '--mem-num', 0, parallel=True)
            commit()

    from src.config import get_config
    if ddim_sweep and get_config(run).model_type == 'ddpm' and not os.path.exists(
        os.path.join(report, f'ddim_sweep_{run_name}_{final_step}.json')
    ):
        sh('eval', '--ckpt', latest, '--cache-dir', cache, '--eval-out', report, '--sweep-only', parallel=True)
        commit()

    subprocess.run([sys.executable, 'tools/make_figures.py', run_dir, '--title', run_name],
                   cwd=code, check=True)
    commit()


def log_gpus(stop, every=300):
    query = 'index,utilization.gpu,memory.used,memory.total,power.draw'
    while not stop.wait(every):
        subprocess.run(['nvidia-smi', f'--query-gpu={query}', '--format=csv,noheader'])


@app.function(image=image, gpu=GPU, cpu=4.0, memory=16384, volumes={'/runs': volume},
              timeout=int(11.5 * 3600), retries=modal.Retries(max_retries=3, initial_delay=30.0))
def run_remote(run, hours, batch_per_gpu, total_steps, base_ch, ch_mults, num_heads, lr,
               schedule, max_images, fid_num, ddim_sweep, eval_only, clock_token=''):
    import torch
    if CODE not in sys.path:
        sys.path.insert(0, CODE)
    from src.config import get_config
    cfg = get_config(run)
    run_name = f'{cfg.name}_{schedule}' if (schedule and schedule != cfg.schedule) else cfg.name
    gpus = torch.cuda.device_count()
    batch_size = (batch_per_gpu * gpus) if batch_per_gpu > 0 else cfg.batch_size
    eff_lr = lr if lr > 0 else cfg.lr * (batch_size / cfg.batch_size) ** 0.5
    print(f'{run_name} ({schedule or cfg.schedule}) | {gpus} GPU(s) | batch {batch_size} | lr {eff_lr:.2e}', flush=True)

    os.environ.setdefault('TORCH_HOME', '/runs/.torch_cache')
    stop = threading.Event()

    def commit_periodically():
        while not stop.wait(600):
            volume.commit()

    threading.Thread(target=commit_periodically, daemon=True).start()
    threading.Thread(target=log_gpus, args=(stop,), daemon=True).start()
    try:
        pipeline(run, run_name, hours, batch_size, eff_lr, total_steps, base_ch, ch_mults,
                 num_heads, schedule, max_images, fid_num, ddim_sweep, eval_only,
                 out='/runs', cache='/runs/.cache', code=CODE, commit=volume.commit,
                 gpus=gpus, compile=True, clock_token=clock_token)
    finally:
        stop.set()
        volume.commit()


@app.function(image=image, gpu=GPU, cpu=4.0, memory=16384, volumes={'/runs': volume}, timeout=3600)
def run_compare(runs: str, dataset: str = 'cifar10', num: int = 5000, out_dir: str = '/runs/compare_cifar10'):
    os.environ.setdefault('TORCH_HOME', '/runs/.torch_cache')
    if CODE not in sys.path:
        sys.path.insert(0, CODE)
    cmd = [
        sys.executable, 'tools/eval_memorization.py',
        '--dataset', dataset,
        '--cache-dir', '/runs/.cache',
        '--out-dir', out_dir,
        '--num', str(num),
        '--runs', *[r.strip() for r in runs.split(',') if r.strip()],
        '--runs-root', '/runs',
    ]
    print('$', ' '.join(cmd), flush=True)
    subprocess.run(cmd, cwd=CODE, check=True)
    volume.commit()


@app.local_entrypoint()
def compare(runs: str = 'cifar10,cifar10_cosine,cifar10_sngan,cifar10_dcgan',
            dataset: str = 'cifar10', num: int = 5000, out_dir: str = '/runs/compare_cifar10'):
    run_compare.remote(runs, dataset, num, out_dir)


@app.local_entrypoint()
def main(run: str = 'cifar10', hours: float = 10.5, batch_per_gpu: int = 0,
         total_steps: int = 0, base_ch: int = 0, ch_mults: str = '',
         num_heads: int = 0, lr: float = 0.0, schedule: str = '',
         max_images: int = 0, fid_num: int = 0, resume: bool = False,
         eval_only: bool = False, ddim_sweep: bool = False):
    token = str(time.time()) if resume else ''
    print(f'launching {run} on {GPU}...', flush=True)
    run_remote.remote(run, hours, batch_per_gpu, total_steps, base_ch, ch_mults,
                      num_heads, lr, schedule, max_images, fid_num, ddim_sweep, eval_only, token)
