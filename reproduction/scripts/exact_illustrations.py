"""Bounded exact evaluations of theorem examples, using at most 16 states."""

import json
import math
from pathlib import Path
import sys
import time
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from discovery.model import Action, Problem, homogeneous_conjunction
from discovery.allocation import policy_table, rate_characterization
from discovery.exact import finite_budget, fixed_fault_finite_horizon_oracle


def example_cases():
    cases = []
    for k in (2, 4):
        cases.append((f'homogeneous_k{k}', homogeneous_conjunction(k, 3, 1)))
    cases.append(('deadline_reversal', Problem(('a', 'b', 'c', 'd'), (15,), 1, 0,
                    tuple(Action(f'single_{j}', 0, 1.2, ((1 << j, 1.0),)) for j in range(4))
                    + (Action('joint', 0, 1, ((15, 1.0),)),))))
    cases.append(('shared_witness', Problem(('a', 'b', 'c'), (3, 5), 3, 1,
                    tuple(Action(f'owner{i}_type{j}', i, 0.6 + (i + j) % 3 / 2,
                                 ((1 << j, .65), (7, .1), (0, .25)))
                          for i in range(3) for j in range(3)))))
    return cases


def main():
    start = time.perf_counter()
    cases = example_cases()
    rows = []
    for name, problem in cases:
        rates = rate_characterization(problem)
        budgets = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
        for method in ('static', 'remaining_uniform', 'progress', 'residual_cut'):
            table = policy_table(problem, method)
            faults = problem.fault_sets()
            for behavior in ('silent', 'selective'):
                blockers = problem.blockers() if behavior == 'selective' else (0,)
                evaluations = [(f, b, finite_budget(problem, table, budgets, f, behavior, b))
                               for f in faults for b in blockers]
                for j, budget in enumerate(budgets):
                    worst = max(evaluations, key=lambda result: result[2][j]['survival'])
                    rows.append({'case': name, 'method': method, 'behavior': behavior,
                                 'budget': budget, 'worst_survival': worst[2][j]['survival'],
                                 'worst_completion': 1 - worst[2][j]['survival'],
                                 'fixed_faults': sorted(worst[0]), 'suppressed_blocker': worst[1],
                                 'restricted_mean_at_that_scenario': worst[2][j]['restricted_mean'],
                                 'theorem_optimal_static_exponent': rates['static'],
                                 'theorem_optimal_adaptive_exponent': rates['adaptive']})
        if not problem.fault_budget:
            oracle = fixed_fault_finite_horizon_oracle(problem, budgets)
            for result in oracle:
                rows.append({'case': name, 'method': 'finite_horizon_oracle_no_faults',
                             'behavior': 'none', 'budget': result['budget'],
                             'worst_survival': result['survival'], 'worst_completion': 1 - result['survival']})
    result = {'kind': 'exact_constructed_model_illustrations_not_llm_results',
              'created_at': datetime.now(timezone.utc).isoformat(),
              'scope': 'Selected static adversary strategies, not exhaustive arbitrary adaptive Byzantine behavior.',
              'numerics': 'Matrix exponential for stationary policies; solve_ivp HJB for the no-fault oracle.',
              'cases': len(cases), 'rows': rows, 'wall_seconds': time.perf_counter() - start}
    output = Path(__file__).resolve().parents[1] / 'results' / 'exact_illustrations.json'
    output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({'cases': len(cases), 'rows': len(rows), 'wall_seconds': result['wall_seconds']}))
    for row in rows:
        if row['case'] == 'deadline_reversal' and row['budget'] == 2 and row['behavior'] != 'selective':
            print(json.dumps(row))


if __name__ == '__main__':
    main()
