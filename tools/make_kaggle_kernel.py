"""Build a folder for `kaggle kernels push` from notebook/kaggle/kaggle_train.ipynb.

    python tools/make_kaggle_kernel.py --user <kaggle-name> --run mnist --max-hours 3
    kaggle kernels push -p build/kaggle_mnist --accelerator NvidiaTeslaT4
"""
import argparse
import json
import os
import re

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--user', required=True)
    p.add_argument('--run', default='mnist')
    p.add_argument('--max-hours', type=float, default=3.0)
    args = p.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, 'notebook', 'kaggle', 'kaggle_train.ipynb')) as f:
        nb = json.load(f)
    settings = {'RUN': repr(args.run), 'MODE': "'train'", 'SESSION': '1',
                'MAX_HOURS': str(args.max_hours), 'EVALUATE': 'True', 'DDIM_SWEEP': 'False'}
    cell = next(c for c in nb['cells'] if c['cell_type'] == 'code')
    source = ''.join(cell['source'])
    for key, value in settings.items():
        source, n = re.subn(rf'^{key} = \S+', f'{key} = {value}', source, flags=re.M)
        assert n == 1, key
    cell['source'] = source.splitlines(True)

    out = os.path.join(root, 'build', f'kaggle_{args.run}')
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'train.ipynb'), 'w') as f:
        json.dump(nb, f, indent=1)
    slug = f'ddpm-{args.run}'.replace('_', '-')
    with open(os.path.join(out, 'kernel-metadata.json'), 'w') as f:
        json.dump({'id': f'{args.user}/{slug}', 'title': slug, 'code_file': 'train.ipynb',
                   'language': 'python', 'kernel_type': 'notebook', 'is_private': True,
                   'enable_gpu': True, 'enable_internet': True,
                   'dataset_sources': [], 'kernel_sources': [], 'competition_sources': []}, f, indent=2)
    print(f'wrote {out}')
