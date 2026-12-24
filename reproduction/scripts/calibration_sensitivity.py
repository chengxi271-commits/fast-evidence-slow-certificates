"""Leave-one-development-source-run-out sensitivity of fitted call allocations.
"""
import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
import argparse
from collections import Counter, defaultdict
import io
import json
from pathlib import Path
import statistics
import sys
import tarfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from discovery.runner import estimated_problem, allocation_to_call_probabilities
from discovery.allocation import robust_progress, robust_marginal, cut_game
from discovery.analysis import completion_at_tokens, restricted_cost, paired_cluster_difference


def build_calibration(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['action']].append(row)
    return {key: {'samples': len(values),
                  'marks': dict(Counter(str(r['mark']) for r in values)),
                  'mean_tokens': statistics.mean(r['input_tokens']+r['output_tokens'] for r in values)}
            for key, values in grouped.items()}


def allocation(problem, method):
    if method == 'progress':
        return robust_progress(problem, problem.full)
    if method == 'marginal_greedy':
        return robust_marginal(problem, problem.full)
    return cut_game(problem)


def objective(problem, method, shares):
    targets = problem.blockers() if method in ('static_fitted', 'residual_cut') else (problem.full,)
    def rate(a, target):
        if method == 'marginal_greedy':
            return a.rate * sum(p*(mark & target).bit_count() for mark,p in a.marks)
        return a.hit_rate(target)
    return min(sum(w*rate(a,b) for w,a in zip(shares,problem.actions) if a.owner not in faults)
               for b in targets for faults in problem.fault_sets())


def sensitivity(rows, representatives):
    original = build_calibration(rows)
    runs = sorted({r['source_run_id'] for r in rows})
    results=[]
    for family,task in representatives.items():
        for faults in (0,1):
            full_problem = estimated_problem(task,original,faults)
            for method in ('progress','marginal_greedy','static_fitted','residual_cut'):
                full = allocation(full_problem,method)
                full_q = allocation_to_call_probabilities(full_problem,full.weights)
                folds=[]
                for run in runs:
                    fitted=build_calibration([r for r in rows if r['source_run_id']!=run])
                    problem=estimated_problem(task,fitted,faults)
                    alloc=allocation(problem,method)
                    q=allocation_to_call_probabilities(problem,alloc.weights)
                    # Value comparison uses the FULL development law, not test outcomes.
                    resource_raw=[p/a.rate for p,a in zip(q,full_problem.actions)]
                    denom=sum(resource_raw)
                    realized=[w/denom for w in resource_raw]
                    value=objective(full_problem,method,realized)
                    folds.append({'left_out':run,'call_probability_tv':sum(abs(a-b) for a,b in zip(q,full_q))/2,
                                  'full_development_objective':value,
                                  'relative_objective_loss':(full.value-value)/full.value if full.value>0 else None,
                                  'support_changed':{i for i,w in enumerate(full_q) if w>1e-8}!={i for i,w in enumerate(q) if w>1e-8}})
                results.append({'family':family,'fault_budget':faults,'method':method,'state':'empty',
                                'full_development_optimum':full.value,'folds':folds,
                                'max_call_tv':max(r['call_probability_tv'] for r in folds),
                                'mean_call_tv':statistics.mean(r['call_probability_tv'] for r in folds),
                                'max_relative_objective_loss':max((r['relative_objective_loss'] for r in folds if r['relative_objective_loss'] is not None),default=None)})
    return {'unit':'leave-one-development-source-run-out','runs':runs,'results':results,
            'interpretation':'Empty-state fitted policy sensitivity only; no test tuning, no performance CI, no causal nonstationarity estimate.'}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--archives',nargs='+',type=Path,required=True)
    p.add_argument('--tasks',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    reps={t['family']:t for t in map(json.loads,args.tasks.read_text(encoding='utf8').splitlines())}
    result={}
    for path in args.archives:
        with tarfile.open(path) as tf:
            member=next(m for m in tf if m.name.startswith('development_calibration_') and m.name.endswith('calibration_calls.jsonl'))
            rows=[json.loads(line) for line in tf.extractfile(member)]
        result[path.name]=sensitivity(rows,reps)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2),encoding='utf8')
if __name__=='__main__': main()
