"""Generate model-separated completion and primary-contrast paper artifacts."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

METHODS = ['central', 'independent', 'vote', 'remaining_uniform', 'debate',
           'egrag_adapted', 'static_fitted', 'marginal_greedy', 'progress', 'residual_cut']
LABELS = ['Central', 'Independent', 'Vote', 'Remaining uniform', 'Debate',
          'EG-RAG adapted', 'Static fitted', 'Marginal greedy', 'Robust progress', 'Residual cut']
FAULTS = ['none', 'silent', 'selective', 'invalid_reference']
FAULT_LABELS = ['No fault', 'Silence', 'Selective', 'Invalid reference']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--summaries', required=True, nargs=2, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--stage', required=True, choices=['pilot', 'test'])
    args = p.parse_args()
    data = [json.loads(path.read_text(encoding='utf-8')) for path in args.summaries]
    for d in data:
        if d.get('split') != args.stage or not d.get('verified_workload_coverage'):
            raise ValueError('Figure input does not have the requested, complete study scope')
        if args.stage == 'test' and {r['method'] for r in d['table']} != set(METHODS):
            raise ValueError('The final table requires all ten declared methods')
    if [d['model'] for d in data] != ['Qwen/Qwen3-4B', 'Qwen/Qwen3-8B']:
        raise ValueError('Supply the 4B and 8B summaries in that order')
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'serif', 'font.size': 8,
                         'axes.labelsize': 8, 'legend.fontsize': 7,
                         'pdf.fonttype': 42, 'ps.fonttype': 42})
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.35), constrained_layout=True, sharey=True)
    styles = [('static_fitted', 'Static fitted', '#2563a6', 'o'),
              ('marginal_greedy', 'Marginal greedy', '#aa642c', 's')]
    for ax, d in zip(axes, data):
        for j, (right, label, color, marker) in enumerate(styles):
            selected = [next(r for r in d['contrasts'] if r['right'] == right
                             and r['fault_behavior'] == f and r['metric'] == 'completion') for f in FAULTS]
            y = np.array([r['difference'] for r in selected])
            lo = np.array([r['interval95'][0] for r in selected])
            hi = np.array([r['interval95'][1] for r in selected])
            ax.errorbar(np.arange(4)+(j-.5)*.15, 100*y,
                        yerr=np.array([y-lo, hi-y])*100, fmt=marker, markersize=4,
                        capsize=2.5, color=color, label=label)
        ax.axhline(0, lw=.7, color='#555555')
        ax.set_xticks(range(4), FAULT_LABELS, rotation=18, ha='right')
        ax.set_title(d['model'].split('/')[-1])
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=.16, lw=.5)
    axes[0].set_ylabel('Completion difference (pp)\nProgress minus comparator')
    axes[0].legend(frameon=False, loc='best')
    for suffix in ['pdf', 'png']:
        fig.savefig(args.output / f'{args.stage}_primary_contrasts.{suffix}', dpi=240, bbox_inches='tight')
    plt.close(fig)

    fig, axes = plt.subplots(2, 4, figsize=(6.8, 3.65), sharex=True, sharey=True, constrained_layout=True)
    colors = ['#2563a6', '#777777', '#b38331', '#338575', '#9a559c']
    curve_methods = ['static_fitted', 'independent', 'marginal_greedy', 'progress', 'residual_cut']
    for row, d in enumerate(data):
        for col, fault in enumerate(FAULTS):
            ax = axes[row, col]
            for j, method in enumerate(curve_methods):
                selected = sorted((r for r in d['curves'] if r['method']==method and r['fault_behavior']==fault),
                                  key=lambda r: r['budget'])
                ax.plot([r['budget']/1000 for r in selected], [r['completion'] for r in selected],
                        color=colors[j], lw=1.25, linestyle=['-', ':', '--', '-.', '-'][j],
                        label=LABELS[METHODS.index(method)])
            if row == 0: ax.set_title(FAULT_LABELS[col], fontsize=8)
            if col == 0: ax.set_ylabel(d['model'].split('/')[-1]+'\nCompletion')
            if row == 1: ax.set_xlabel('Budget (k tokens)')
            ax.set(xlim=(0, 25), ylim=(0, 1), xticks=[0, 12, 24])
            ax.spines[['top', 'right']].set_visible(False)
            ax.grid(axis='y', alpha=.15, lw=.5)
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=3, frameon=False, fontsize=7)
    for suffix in ['pdf', 'png']:
        fig.savefig(args.output / f'{args.stage}_budget_curves.{suffix}', dpi=240, bbox_inches='tight')
    plt.close(fig)

    lines = [r'\begin{table*}[t]', r'\centering',
             r'\caption{Valid certificate completion (\%) at 24,576 tokens on satisfiable queries. Each model is analyzed separately with equal source-run weights. Central access is evaluated only without a faulty distributed owner.}',
             r'\label{tab:record_completion}', r'\begin{tabular}{lrrrrrrrr}',r'\toprule',
             r'& \multicolumn{4}{c}{Qwen3-4B} & \multicolumn{4}{c}{Qwen3-8B}\\',
             r'Method & None & Silence & Selective & Invalid & None & Silence & Selective & Invalid\\',r'\midrule']
    for method, label in zip(METHODS, LABELS):
        values = []
        for d in data:
            for fault in FAULTS:
                found = [r for r in d['table'] if r['method']==method and r['fault_behavior']==fault]
                values.append(f"{100*found[0]['completion']:.1f}" if found else '--')
        lines.append(label+' & '+' & '.join(values)+r'\\')
    lines.extend([r'\bottomrule',r'\end{tabular}',r'\end{table*}'])
    (args.output / f'{args.stage}_completion_table.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (args.output / f'{args.stage}_figure_sources.json').write_text(json.dumps({
        'stage': args.stage, 'sources': [str(p) for p in args.summaries],
        'models': [d['model'] for d in data], 'revisions': [d['revision'] for d in data],
        'intervals': 'Pointwise 95% paired source-run bootstrap'}, indent=2),encoding='utf-8')


if __name__ == '__main__':
    main()
