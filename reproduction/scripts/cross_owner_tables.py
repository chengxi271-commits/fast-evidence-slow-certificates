"""Render completion and restricted-cost tables for two-owner certificates."""
import argparse
import json
from pathlib import Path

METHODS=[('independent','Independent'),('static_fitted','Static fitted'),
         ('marginal_greedy','Marginal greedy'),('progress','Robust progress'),('residual_cut','Residual cut')]
CONDITIONS=('none','silent','selective')

def render(summaries, metric, caption, label):
    placement='t' if metric=='completion' else 'H'
    lines=[r'\begin{table}['+placement+']',r'\centering',r'\caption{'+caption+'}',r'\label{'+label+'}',
           r'\begin{tabular}{llrrr}',r'\toprule',r'Model & Policy & None & Silent & Selective\\',r'\midrule']
    for index,s in enumerate(summaries):
        rows={(r['method'],r['fault_behavior']):r for r in s['table']}
        model='4B' if s['model'].endswith('4B') else '8B'
        if index:lines.append(r'\midrule')
        for j,(method,name) in enumerate(METHODS):
            values=[rows[(method,c)][metric] for c in CONDITIONS]
            cells=[f'{100*v:.1f}' if metric=='completion' else f'{v:,.1f}' for v in values]
            lines.append(' & '.join([model if j==0 else '',name,*cells])+r'\\')
    lines.extend([r'\bottomrule',r'\end{tabular}',r'\end{table}'])
    return '\n'.join(lines)+'\n'

def main():
    p=argparse.ArgumentParser();p.add_argument('--summaries',nargs=2,type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    summaries=sorted([json.loads(p.read_text()) for p in args.summaries],key=lambda s:s['model'])
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'cross_owner_completion.tex').write_text(render(summaries,'completion',
        r'Completion (\%) for Qwen3-4B and Qwen3-8B when every satisfiable certificate requires two owners. Limits are six calls and 24,576 tokens; each model uses the same 12 positive source runs.',
        'tab:cross_owner'),encoding='utf-8')
    (args.output/'cross_owner_cost.tex').write_text(render(summaries,'restricted_tokens',
        r'Restricted completion cost (tokens) in the controlled two-owner partition. Unfinished episodes receive cost 24,576; lower is better.',
        'tab:cross_owner_cost'),encoding='utf-8')

if __name__=='__main__':main()
