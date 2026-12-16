"""Compare FID-vs-step curves across multiple runs on one plot.

    python tools/compare_runs.py reports/cifar10_compare.png reports/cifar10:linear reports/cifar10_cosine:cosine
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def _fmt_count(n):
    return f'{n // 1000}k' if n >= 1000 and n % 1000 == 0 else str(n)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out')
    p.add_argument('runs', nargs='+', help='folder:label specs')
    p.add_argument('--title', default='FID vs training step')
    args = p.parse_args()

    fig, ax = plt.subplots(figsize=(6.5, 4))
    for i, spec in enumerate(args.runs):
        folder, label = spec.split(':', 1)
        curve = {}
        for path in glob.glob(os.path.join(folder, 'report', 'curve', 'metrics_*.json')):
            with open(path) as f:
                d = json.load(f)
            curve[d['step']] = (d['frechet_inception_distance'], d.get('num_fake', 10000))
        final = None
        for path in glob.glob(os.path.join(folder, 'report', 'final', 'metrics_*.json')):
            with open(path) as f:
                d = json.load(f)
            final = (d['step'], d['frechet_inception_distance'], d.get('num_fake', 50000))
        steps = sorted(curve)
        if steps:
            n_curve = _fmt_count(curve[steps[0]][1])
            ax.plot([s / 1000 for s in steps], [curve[s][0] for s in steps], 'o-',
                    color=f'C{i}', label=f'{label} ({n_curve} samples)')
        if final:
            ax.plot(final[0] / 1000, final[1], '*', ms=14, color=f'C{i}',
                    label=f'{label} ({_fmt_count(final[2])} samples)')
    ax.set_xlabel('step (thousands)')
    ax.set_ylabel('FID (lower is better)')
    ax.grid(alpha=0.3)
    ax.legend()
    ax.set_title(args.title)
    fig.savefig(args.out, dpi=130, bbox_inches='tight')
    print('wrote', args.out)
