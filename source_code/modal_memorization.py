"""Post-hoc metrics on Modal for the 32x32 runs (no training): the ones the 64x64 runs already have
(test FID, VLB NLL, rate-distortion, DDIM ODE reconstruction), the DDIM (S, eta) sweep and the
nearest-neighbour memorization audit (DDPM vs. VAE vs. real test images).

    set -a; source .env; set +a
    MODAL_TOKEN_ID=$MODAL_TOKEN_ID_3 MODAL_TOKEN_SECRET=$MODAL_TOKEN_SECRET_3 \
        modal run --detach modal_memorization.py
    modal volume get ddpm-extra-eval / results/      # then copy into reports/<run>/report/extra/

Only code, the checkpoints and the VAE weights are uploaded (never .env). Results are written to the
Modal volume `ddpm-extra-eval`, one folder per job.
"""
import os
import subprocess
import sys

import modal

VAE = os.environ.get('VAE_DIR', '/Users/nguyenduylong/Desktop/ZenAI/training/PHASE 2/VAE')
CODE = '/root/ddpm'
GPU = os.environ.get('DDPM_GPU', 'L40S')

# job name -> (preset, checkpoint, what to run)
JOBS = {
    'mnist': ('mnist', 'checkpoints/mnist/ema_0030000.pt', ('metrics', 'memorization')),
    'fashion_mnist': ('fashion_mnist', 'checkpoints/fashion_mnist/ema_0040000.pt', ('metrics', 'memorization')),
    'cifar10': ('cifar10', 'checkpoints/cifar10_linear_100k/ema_0100000.pt', ('metrics', 'memorization')),
    'cifar10_cosine': ('cifar10_cosine', 'checkpoints/cifar10_cosine/ema_0100000.pt',
                       ('metrics', 'memorization')),
    # full GAN-comparison metric set (src/metrics.py): 50k samples, mode coverage, density/coverage, L2 memorization
    'cifar10_gan_setting': ('cifar10', 'checkpoints/cifar10_linear_100k/ema_0100000.pt', ('gan_setting',)),
    'cifar10_cosine_gan_setting': ('cifar10_cosine', 'checkpoints/cifar10_cosine/ema_0100000.pt', ('gan_setting',)),
    'cifar10_cosine_sweep': ('cifar10_cosine', 'checkpoints/cifar10_cosine/ema_0100000.pt', ('sweep',)),
}

app = modal.App('ddpm-extra-eval')
volume = modal.Volume.from_name('ddpm-extra-eval', create_if_missing=True)
image = modal.Image.debian_slim(python_version='3.11').pip_install(
    'torch', 'torchvision', 'numpy', 'pillow', 'matplotlib', 'torch-fidelity', 'datasets')
image = image.add_local_dir('src', f'{CODE}/src', ignore=['**/__pycache__'])
image = image.add_local_dir('tools', f'{CODE}/tools', ignore=['**/__pycache__'])
image = image.add_local_file('run.py', f'{CODE}/run.py')
for _, ckpt, _ in {v[1]: v for v in JOBS.values()}.values():
    image = image.add_local_file(ckpt, f'/root/{ckpt}')
image = image.add_local_dir(f'{VAE}/pyimagesearch', '/root/vae/pyimagesearch', ignore=['**/__pycache__'])
image = image.add_local_file(f'{VAE}/output/model_weights/best_vae.pt',
                             '/root/vae/output/model_weights/best_vae.pt')


@app.function(image=image, gpu=GPU, timeout=4 * 3600, cpu=4.0, memory=32768, volumes={'/vol': volume})
def run_job(job: str, num: int = 10000, sweep_num: int = 5000):
    preset, ckpt, tasks = JOBS[job]
    ckpt = f'/root/{ckpt}'
    cache, out = '/tmp/cache', f'/vol/{job}'
    os.makedirs(out, exist_ok=True)

    def sh(*cmd):
        print('$', *cmd, flush=True)
        subprocess.run(cmd, cwd=CODE, check=True, env={**os.environ, 'PYTHONPATH': CODE})

    run = [sys.executable, 'run.py', '--run', preset, '--cache-dir', cache, '--ckpt', ckpt, '--eval-out', out]
    sh(*run, '--stage', 'prepare')
    if 'metrics' in tasks:
        # train + test FID (+IS on CIFAR-10), VLB NLL, rate-distortion and DDIM ODE reconstruction
        sh(*run, '--stage', 'eval', '--num', str(num), '--num-real', '50000')
    if 'gan_setting' in tasks:
        sh(*run, '--stage', 'eval', '--num', '50000', '--num-real', '50000', '--mem-num', '5000')
    if 'sweep' in tasks:
        sh(*run, '--stage', 'eval', '--sweep-only', '--sweep-num', str(sweep_num), '--num-real', '10000')
    if 'memorization' in tasks:
        vae = ['--vae-dir', '/root/vae'] if preset == 'mnist' else []
        sh(sys.executable, 'tools/memorization.py', '--ckpt', ckpt, '--num', str(num),
           '--cache-dir', cache, '--out', out, *vae)

    volume.commit()
    return sorted(os.listdir(out))


@app.local_entrypoint()
def main(jobs: str = 'cifar10_gan_setting,cifar10_cosine_gan_setting', num: int = 10000, sweep_num: int = 5000):
    calls = [run_job.spawn(n, num, sweep_num) for n in jobs.split(',')]
    for n, c in zip(jobs.split(','), calls):
        print(n, c.object_id)
