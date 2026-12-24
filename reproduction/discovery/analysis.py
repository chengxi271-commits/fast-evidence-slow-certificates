"""Paired source-run analysis of observed, budget-censored completion."""

from collections import defaultdict
import random
import statistics


def completion_at_tokens(row, budget):
    return float(any(call['certificate_complete'] and call['tokens_cumulative'] <= budget
                     for call in row['calls']))


def restricted_cost(row, budget):
    times = [c['tokens_cumulative'] for c in row['calls'] if c['certificate_complete']]
    return min(times[0], budget) if times else budget


def cluster_means(rows, method, behavior, metric, budget):
    clusters = defaultdict(list)
    for row in rows:
        if row['method'] == method and row['fault_behavior'] == behavior and row['private_satisfiable']:
            if row['status'] == 'context_limit':
                raise ValueError('Context failures require task-contract repair before confirmatory analysis')
            clusters[row['source_run_id']].append(metric(row, budget))
    return {key: statistics.mean(values) for key, values in clusters.items()}


def paired_cluster_difference(rows, left, right, behavior, budget, metric=completion_at_tokens,
                              draws=2000, seed=20260921):
    # Match complete paired experimental units before averaging within source runs.
    units = defaultdict(dict)
    for row in rows:
        if row['method'] not in (left, right) or row['fault_behavior'] != behavior or not row['private_satisfiable']:
            continue
        key = (row['source_run_id'], row['episode_id'], row['seed'], row['fault_owner'], row['suppressed_slot'])
        if row['method'] in units[key]:
            raise ValueError(f'Duplicate experimental unit: {key}')
        if row['status'] == 'context_limit':
            raise ValueError('Context failure is not an ordinary incomplete certificate')
        units[key][row['method']] = metric(row, budget)
    if any(set(values) != {left, right} for values in units.values()):
        raise ValueError('Incomplete method pairing; do not silently drop failed runs')
    clusters = defaultdict(list)
    for key, values in units.items():
        clusters[key[0]].append(values[left] - values[right])
    differences = [statistics.mean(clusters[key]) for key in sorted(clusters)]
    if not differences:
        raise ValueError('No paired source runs')
    point = statistics.mean(differences)
    if len(differences) < 2:
        return {'difference': point, 'clusters': len(differences), 'interval95': None,
                'reason': 'A single source run does not support a between-run bootstrap interval'}
    rng = random.Random(seed)
    samples = sorted(statistics.mean(rng.choices(differences, k=len(differences))) for _ in range(draws))
    return {'difference': point, 'clusters': len(differences),
            'interval95': [samples[int(.025 * (draws - 1))], samples[int(.975 * (draws - 1))]],
            'bootstrap_draws': draws, 'seed': seed, 'weighting': 'equal source-run weights'}
