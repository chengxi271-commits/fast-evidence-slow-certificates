"""Exact matched-marginal worlds across proof structure and persistent faults."""
import json
from pathlib import Path
import sys
import time
from datetime import datetime, timezone
from math import exp, factorial

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from discovery.model import Action, Problem
from discovery.allocation import policy_table, rate_characterization
from discovery.exact import finite_budget


def worlds():
    families = {'conjunction': (7,), 'disjunction': (1, 2, 4),
                'shared_premise': (3, 5), 'majority': (3, 5, 6), 'alternatives': (1, 6)}
    for family, witnesses in families.items():
        for faults in (0, 1):
            for heterogeneous in (False, True):
                for rho in (0.0, .5, 1.0):
                    actions = []
                    for owner in range(3):
                        for j, (a, b) in enumerate([(1, 2), (2, 4), (1, 4)]):
                            rate = [.6, 1., 1.4][(owner+j) % 3] if heterogeneous else 1.
                            marks = ((a | b, rho/2), (0, rho/2),
                                     (a, (1-rho)/2), (b, (1-rho)/2))
                            actions.append(Action(f'{owner}:pair{j}', owner, rate, marks))
                    yield {'family': family, 'fault_budget': faults,
                           'heterogeneous': heterogeneous, 'correlation': rho}, Problem(
                               ('a', 'b', 'c'), witnesses, 3, faults, tuple(actions))


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--output', required=True, type=Path)
    args = p.parse_args()
    start = time.perf_counter()
    rows, rate_rows = [], []
    budgets = [.5, 1., 2., 4., 8.]
    for spec, problem in worlds():
        rates = rate_characterization(problem)
        rate_rows.append({**spec, **rates})
        for method in ['static', 'remaining_uniform', 'marginal_greedy', 'progress', 'residual_cut']:
            table = policy_table(problem, method)
            for behavior in ['silent', 'selective']:
                blockers = problem.blockers() if behavior == 'selective' else [0]
                values = [(f, b, finite_budget(problem, table, budgets, f, behavior, b))
                          for f in problem.fault_sets() for b in blockers]
                for index, budget in enumerate(budgets):
                    f, b, sequence = max(values, key=lambda x: x[2][index]['survival'])
                    result = sequence[index]
                    if method == 'progress':
                        rate = rates['adaptive']
                        bound = exp(-rate*budget)*sum((rate*budget)**j/factorial(j) for j in range(3))
                        if result['survival'] > bound + 1e-8:
                            raise AssertionError('Progress guarantee violated in exact model')
                    rows.append({**spec, 'method': method, 'behavior': behavior, **result,
                                 'fixed_faults': sorted(f), 'suppressed_blocker': b})
    # Same action/atom marginals imply unchanged conjunction exponents across rho.
    for faults in (0, 1):
        for heterogeneous in (False, True):
            subset = [r for r in rate_rows if r['family'] == 'conjunction'
                      and r['fault_budget'] == faults and r['heterogeneous'] == heterogeneous]
            for field in ['static', 'adaptive']:
                if max(r[field] for r in subset)-min(r[field] for r in subset) > 1e-8:
                    raise AssertionError('Matched-marginal conjunction rates changed')
    result = {'kind': 'exact_matched_marginal_constructed_worlds_not_llm_performance',
              'created_at': datetime.now(timezone.utc).isoformat(),
              'worlds': len(rate_rows), 'rate_rows': rate_rows, 'rows': rows,
              'scope': 'Exact CTMC evaluation of fixed silence and fixed blocker-selective strategies; '
                       'not exhaustive optimization over adaptive Byzantine deliveries.',
              'wall_seconds': time.perf_counter()-start}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps({'worlds': len(rate_rows), 'rows': len(rows), 'wall_seconds': result['wall_seconds']}))


if __name__ == '__main__':
    main()
