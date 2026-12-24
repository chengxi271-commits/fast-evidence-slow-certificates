"""Analytic finite-budget and tail comparison for the four-premise example."""

from pathlib import Path
import json
import math
import numpy as np
from scipy.optimize import brentq
from scipy.special import gammainc, gammaincc
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
k, singleton_rate, joint_rate = 4, 1.2, 1.0


def log_ratio(t):
    return math.log(sum((singleton_rate*t)**j/math.factorial(j) for j in range(k))) - (singleton_rate-joint_rate)*t


def main():
    cross = brentq(log_ratio, 1, 100)
    t_early = np.linspace(0, 8, 241)
    t_tail = np.linspace(0, 80, 321)
    plt.rcParams.update({'font.family': 'serif', 'font.size': 8,
                         'axes.labelsize': 8, 'legend.fontsize': 7,
                         'pdf.fonttype': 42, 'ps.fonttype': 42})
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.35), constrained_layout=True)
    blue, orange = '#2563a6', '#c45b27'
    axes[0].plot(t_early, -np.expm1(-joint_rate*t_early), color=blue, lw=1.8, label='Static joint action')
    axes[0].plot(t_early, gammainc(k, singleton_rate*t_early), color=orange, lw=1.8,
                 linestyle='--', label='Robust progress')
    axes[0].set(xlabel='Resource budget', ylabel='Certificate completion probability',
                xlim=(0, 8), ylim=(0, 1.02), title='(a) Finite-budget completion')
    axes[0].legend(frameon=False, loc='lower right')
    axes[1].semilogy(t_tail, np.exp(-joint_rate*t_tail), color=blue, lw=1.8)
    axes[1].semilogy(t_tail, gammaincc(k, singleton_rate*t_tail), color=orange, lw=1.8, linestyle='--')
    axes[1].axvline(cross, color='#777777', lw=.8, linestyle=':')
    axes[1].annotate(f'Crossover at {cross:.1f}', xy=(cross, math.exp(-cross)),
                     xytext=(30, 1e-9), arrowprops={'arrowstyle': '->', 'color': '#555555'}, fontsize=7)
    axes[1].set(xlabel='Resource budget', ylabel='Certificate incompletion probability',
                xlim=(0, 80), ylim=(1e-38, 1.1), title='(b) Exact analytic tails')
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=.16, linewidth=.5)
    out = ROOT / 'computed/figures'; out.mkdir(parents=True,exist_ok=True)
    fig.savefig(out / 'rate_deadline.pdf', bbox_inches='tight')
    fig.savefig(out / 'rate_deadline.png', dpi=220, bbox_inches='tight')
    metadata = {'kind': 'analytic_curves_not_fitted_empirical_tails', 'k': k,
                'singleton_rate': singleton_rate, 'joint_rate': joint_rate,
                'crossover_budget': cross, 'survival_at_crossover': math.exp(-cross),
                'budget2_static_completion': -math.expm1(-2),
                'budget2_progress_completion': float(gammainc(k, singleton_rate*2))}
    (ROOT / 'results/figure_exact.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
