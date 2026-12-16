"""Generate report curves for a run folder (e.g. runs/cifar10 or reports/cifar10):

    python tools/make_figures.py reports/cifar10 --title "CIFAR-10"

Produces (when the corresponding logs/metrics exist):
- loss.png            training loss vs step (DDPM MSE or GAN G/D losses)
- fid_curve.png       FID vs training step
- is_curve.png        Inception Score (+/- std) vs training step (CIFAR-10)
- prc_curve.png       Precision, Recall & Coverage vs training step (mode collapse diagnostics)
- rate_distortion.png DDPM Fig. 5 style Rate (bits/dim) & Distortion (RMSE [0,255]) curves
- ddim_sweep.png      DDIM Table 1 / Fig. 4 style FID & sampling time vs steps S and eta
"""
import argparse
import csv
import glob
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def _fmt_count(n):
    return f'{n // 1000}k' if n >= 1000 and n % 1000 == 0 else str(n)


def read_metric_series(folder, key='frechet_inception_distance', std_key=None):
    out = {}
    for path in glob.glob(os.path.join(folder, 'metrics_*.json')):
        with open(path) as f:
            d = json.load(f)
        if key in d:
            out[d['step']] = (d[key], d.get(std_key) if std_key else None, d.get('num_fake', 0))
    return dict(sorted(out.items()))


def plot_loss(folder, title):
    log_path = os.path.join(folder, 'log.csv')
    if not os.path.exists(log_path):
        return False
    with open(log_path) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return False

    fig, ax = plt.subplots(figsize=(8, 3.5))
    if 'loss' in rows[0]:
        last = {int(r['step']): float(r['loss']) for r in rows}
        steps = sorted(last)
        ax.plot([s / 1000 for s in steps], [last[s] for s in steps])
        ax.set_ylabel('training loss (MSE)')
    elif 'loss_g' in rows[0] and 'loss_d' in rows[0]:
        last_g = {int(r['step']): float(r['loss_g']) for r in rows}
        last_d = {int(r['step']): float(r['loss_d']) for r in rows}
        steps = sorted(last_g)
        xs = [s / 1000 for s in steps]
        ax.plot(xs, [last_g[s] for s in steps], label='Generator (G)', alpha=0.9)
        ax.plot(xs, [last_d[s] for s in steps], label='Discriminator (D)', alpha=0.9)
        ax.set_ylabel('adversarial loss')
        ax.legend()
    else:
        plt.close(fig)
        return False
    ax.set_xlabel('step (thousands)')
    ax.set_title(title)
    ax.grid(alpha=0.3)
    fig.savefig(os.path.join(folder, 'loss.png'), dpi=130, bbox_inches='tight')
    plt.close(fig)
    return True


def plot_fid_and_is(folder, title):
    report = os.path.join(folder, 'report')
    series = {
        'curve': ('10k samples, DDIM', 'o-'),
        'mid': ('10k samples, DDIM (mid-run)', 'o-'),
        'early': ('10k samples, DDIM 50', 's--'),
    }

    # FID curve
    fid_fig, fid_ax = plt.subplots(figsize=(6.5, 4))
    has_fid = False
    for name, (label, style) in series.items():
        data = read_metric_series(os.path.join(report, name), 'frechet_inception_distance')
        if data:
            has_fid = True
            fid_ax.plot([s / 1000 for s in data], [v[0] for v in data.values()], style, label=label, alpha=0.85)
    final_fid = read_metric_series(os.path.join(report, 'final'), 'frechet_inception_distance')
    if not final_fid:
        final_fid = read_metric_series(report, 'frechet_inception_distance')
    for s, (val, _, n_fake) in final_fid.items():
        has_fid = True
        fid_ax.plot(s / 1000, val, '*', ms=14, color='C3', label=f'final ({_fmt_count(n_fake)} samples)')
    if has_fid:
        fid_ax.set_xlabel('step (thousands)')
        fid_ax.set_ylabel('FID (lower is better)')
        fid_ax.grid(alpha=0.3)
        fid_ax.legend()
        fid_ax.set_title(f'{title}: FID against training step')
        fid_fig.savefig(os.path.join(folder, 'fid_curve.png'), dpi=130, bbox_inches='tight')
    plt.close(fid_fig)

    # Inception Score curve (when available, e.g. CIFAR-10)
    is_fig, is_ax = plt.subplots(figsize=(6.5, 4))
    has_is = False
    for name, (label, style) in series.items():
        data = read_metric_series(os.path.join(report, name), 'inception_score_mean', 'inception_score_std')
        if data:
            has_is = True
            xs = [s / 1000 for s in data]
            ys = [v[0] for v in data.values()]
            es = [v[1] or 0.0 for v in data.values()]
            is_ax.errorbar(xs, ys, yerr=es, fmt=style, capsize=3, label=label, alpha=0.85)
    final_is = read_metric_series(os.path.join(report, 'final'), 'inception_score_mean', 'inception_score_std')
    if not final_is:
        final_is = read_metric_series(report, 'inception_score_mean', 'inception_score_std')
    for s, (val, std, n_fake) in final_is.items():
        has_is = True
        is_ax.errorbar([s / 1000], [val], yerr=[std or 0.0], fmt='*', ms=14, color='C3',
                       capsize=4, label=f'final ({_fmt_count(n_fake)} samples)')
    if has_is:
        is_ax.set_xlabel('step (thousands)')
        is_ax.set_ylabel('Inception Score (higher is better)')
        is_ax.grid(alpha=0.3)
        is_ax.legend()
        is_ax.set_title(f'{title}: Inception Score against training step')
        is_fig.savefig(os.path.join(folder, 'is_curve.png'), dpi=130, bbox_inches='tight')
    plt.close(is_fig)
    return has_fid, has_is


def plot_prc_curve(folder, title):
    report = os.path.join(folder, 'report')
    curve_dir = os.path.join(report, 'curve')
    final_dir = os.path.join(report, 'final')
    metrics_spec = [
        ('precision', 'Precision (fidelity)', 'o-'),
        ('recall', 'Recall (mode coverage)', 's-'),
        ('coverage', 'Coverage (k=5)', '^-'),
        ('modes_covered_100', 'Modes covered (K=100)', 'd--'),
    ]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    has_any = False
    for idx, (key, label, style) in enumerate(metrics_spec):
        pts = read_metric_series(curve_dir, key)
        fin = read_metric_series(final_dir, key) or read_metric_series(report, key)
        combined = {**pts, **fin}
        if combined:
            has_any = True
            xs = [s / 1000 for s in sorted(combined)]
            ys = [combined[s][0] for s in sorted(combined)]
            ax.plot(xs, ys, style, color=f'C{idx}', label=label, alpha=0.9)
    if has_any:
        ax.set_xlabel('step (thousands)')
        ax.set_ylabel('score (higher is better)')
        ax.set_ylim(0.0, 1.05)
        ax.grid(alpha=0.3)
        ax.legend()
        ax.set_title(f'{title}: Fidelity & Mode Coverage Diagnostics')
        fig.savefig(os.path.join(folder, 'prc_curve.png'), dpi=130, bbox_inches='tight')
    plt.close(fig)
    return has_any


def plot_rate_distortion(folder, title):
    report = os.path.join(folder, 'report')
    candidates = sorted(
        glob.glob(os.path.join(report, 'final', 'metrics_*.json'))
        + glob.glob(os.path.join(report, 'metrics_*.json'))
    )
    rd = None
    for p in reversed(candidates):
        with open(p) as f:
            d = json.load(f)
        if d.get('rate_distortion'):
            rd = d['rate_distortion']
            break
    if not rd:
        return False

    steps = [r['reverse_step'] for r in rd]
    rates = [r['rate_bpd'] for r in rd]
    dists = [r['distortion_rmse'] for r in rd]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.6))
    axes[0].plot(steps, dists, 'o-', color='C0')
    axes[0].set_xlabel('Reverse process steps (T - t + 1)')
    axes[0].set_ylabel('Distortion (RMSE [0, 255])')
    axes[0].set_title('Distortion vs Time')
    axes[0].grid(alpha=0.3)

    axes[1].plot(steps, rates, 'o-', color='C1')
    axes[1].set_xlabel('Reverse process steps (T - t + 1)')
    axes[1].set_ylabel('Rate (bits/dim)')
    axes[1].set_title('Rate vs Time')
    axes[1].grid(alpha=0.3)

    axes[2].plot(rates, dists, 'o-', color='C2')
    axes[2].set_xlabel('Rate (bits/dim)')
    axes[2].set_ylabel('Distortion (RMSE [0, 255])')
    axes[2].set_title('Rate-Distortion Tradeoff')
    axes[2].grid(alpha=0.3)

    fig.suptitle(f'{title}: Rate-Distortion (DDPM Fig. 5)', y=1.03)
    fig.savefig(os.path.join(folder, 'rate_distortion.png'), dpi=130, bbox_inches='tight')
    plt.close(fig)
    return True


def plot_ddim_sweep(folder, title):
    report = os.path.join(folder, 'report')
    candidates = sorted(
        glob.glob(os.path.join(report, 'final', 'ddim_sweep_*.json'))
        + glob.glob(os.path.join(report, 'ddim_sweep_*.json'))
    )
    if not candidates:
        return False
    with open(candidates[-1]) as f:
        rows = json.load(f)
    if not rows:
        return False

    etas = []
    for r in rows:
        if r['eta'] not in etas:
            etas.append(r['eta'])

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    for eta in etas:
        sub = sorted([r for r in rows if r['eta'] == eta], key=lambda x: x['steps'])
        xs = [r['steps'] for r in sub]
        fids = [r['fid'] for r in sub]
        secs = [r['sample_seconds'] for r in sub]
        label = r'$\hat{\sigma}$' if eta == 'hat' else f'eta={eta}'
        axes[0].plot(xs, fids, 'o-', label=label)
        axes[1].plot(xs, secs, 'o-', label=label)

    axes[0].set_xscale('log')
    axes[0].set_xlabel('Sampling steps S')
    axes[0].set_ylabel('FID (lower is better)')
    axes[0].set_title('FID vs Sampling Steps')
    axes[0].grid(alpha=0.3, which='both')
    axes[0].legend()

    axes[1].set_xscale('log')
    axes[1].set_xlabel('Sampling steps S')
    axes[1].set_ylabel('Sampling time (seconds)')
    axes[1].set_title('Wall-Clock Sampling Time vs Steps')
    axes[1].grid(alpha=0.3, which='both')
    axes[1].legend()

    fig.suptitle(f'{title}: DDIM Step & Variance Ablation', y=1.02)
    fig.savefig(os.path.join(folder, 'ddim_sweep.png'), dpi=130, bbox_inches='tight')
    plt.close(fig)
    return True


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('folder')
    p.add_argument('--title', default='')
    args = p.parse_args()
    title = args.title or os.path.basename(os.path.abspath(args.folder))

    made = []
    if plot_loss(args.folder, title):
        made.append('loss.png')
    has_fid, has_is = plot_fid_and_is(args.folder, title)
    if has_fid:
        made.append('fid_curve.png')
    if has_is:
        made.append('is_curve.png')
    if plot_prc_curve(args.folder, title):
        made.append('prc_curve.png')
    if plot_rate_distortion(args.folder, title):
        made.append('rate_distortion.png')
    if plot_ddim_sweep(args.folder, title):
        made.append('ddim_sweep.png')
    print('wrote', ', '.join(made) if made else 'no figures (no matching logs/metrics found)', 'in', args.folder)
