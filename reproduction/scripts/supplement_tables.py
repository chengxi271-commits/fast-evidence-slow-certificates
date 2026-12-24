"""Render full restricted-cost tables from verified model-separated summaries."""
import argparse
import json
from pathlib import Path
from plot_record_results import METHODS, LABELS, FAULTS


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--summaries', required=True, nargs=2, type=Path)
    p.add_argument('--output', required=True, type=Path)
    args = p.parse_args()
    lines = [r'\begin{table}[H]', r'\centering',
             r'\caption{Restricted mean completion cost in tokens, with unfinished episodes assigned 24,576. All values use equal positive source-run weights. These costs differ from tokens actually spent on unsuccessful calls.}',
             r'\label{tab:restricted_cost}', r'\begin{tabular}{lrrrr}', r'\toprule',
             r'Method & No fault & Silence & Selective & Invalid reference\\', r'\midrule']
    for path in args.summaries:
        d = json.loads(path.read_text(encoding='utf-8'))
        if d['split'] != 'test' or not d['verified_workload_coverage']:
            raise ValueError('Use complete confirmation results')
        lines.append(r'\multicolumn{5}{l}{\textbf{'+d['model'].split('/')[-1]+r'}}\\')
        for method, label in zip(METHODS, LABELS):
            values = []
            for fault in FAULTS:
                selected = [r for r in d['table'] if r['method']==method and r['fault_behavior']==fault]
                values.append(f"{selected[0]['restricted_tokens']:,.1f}" if selected else '--')
            lines.append(label+' & '+' & '.join(values)+r'\\')
        lines.append(r'\midrule')
    lines[-1] = r'\bottomrule'
    lines.extend([r'\end{tabular}', r'\end{table}'])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text('\n'.join(lines)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
