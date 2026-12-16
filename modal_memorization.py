"""L2 memorization of the MNIST DDPM vs. the VAE on one Modal GPU (no training).

    set -a; source .env; set +a
    MODAL_TOKEN_ID=$MODAL_TOKEN_ID_3 MODAL_TOKEN_SECRET=$MODAL_TOKEN_SECRET_3 \\
        modal run modal_memorization.py

Only the code, the MNIST checkpoint and the VAE weights are uploaded (never .env).
"""
import json
import os
import subprocess
import sys

import modal

VAE = os.environ.get('VAE_DIR', '/Users/nguyenduylong/Desktop/ZenAI/training/PHASE 2/VAE')
CODE = '/root/ddpm'

app = modal.App('ddpm-memorization')
image = modal.Image.debian_slim(python_version='3.11').pip_install(
    'torch', 'torchvision', 'numpy', 'pillow')
image = image.add_local_dir('src', f'{CODE}/src', ignore=['**/__pycache__'])
for name in ('prepare_data.py', 'tools/memorization.py'):
    image = image.add_local_file(name, f'{CODE}/{name}')
image = image.add_local_file('checkpoints/mnist/latest.pt', '/root/mnist_latest.pt')
image = image.add_local_dir(f'{VAE}/pyimagesearch', '/root/vae/pyimagesearch', ignore=['**/__pycache__'])
image = image.add_local_file(f'{VAE}/output/model_weights/best_vae.pt',
                             '/root/vae/output/model_weights/best_vae.pt')


@app.function(image=image, gpu='L4', timeout=3600)
def run(num: int = 10000, steps: int = 100):
    def sh(*cmd):
        print('$', *cmd, flush=True)
        subprocess.run(cmd, cwd=CODE, check=True, env={**os.environ, 'PYTHONPATH': CODE})
    sh(sys.executable, 'prepare_data.py', '--run', 'mnist', '--cache-dir', '/tmp/cache')
    sh(sys.executable, 'tools/memorization.py', '--ckpt', '/root/mnist_latest.pt', '--num', str(num),
       '--steps', str(steps), '--cache-dir', '/tmp/cache', '--vae-dir', '/root/vae', '--out', '/tmp/out')
    return {f: json.load(open(f'/tmp/out/{f}')) for f in os.listdir('/tmp/out')}


@app.local_entrypoint()
def main(num: int = 10000, steps: int = 100):
    results = run.remote(num, steps)
    os.makedirs('reports/mnist/report', exist_ok=True)
    for name, data in results.items():
        with open(f'reports/mnist/report/{name}', 'w') as f:
            json.dump(data, f, indent=2)
        print(json.dumps(data, indent=2))
