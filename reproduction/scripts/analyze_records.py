"""Stream raw episodes into auditable, source-run-clustered summaries."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from discovery.analysis import completion_at_tokens, restricted_cost, paired_cluster_difference
from discovery.controls import compare_frozen, minimum_honest_owners
from discovery.verify import CertificateVerifier


def expected_units(manifest, tasks):
    selected = [t for t in tasks.values() if t['split'] == manifest['split']]
    if manifest.get('limit_tasks'):
        selected = selected[:manifest['limit_tasks']]
    methods = ([manifest['method']] if manifest.get('method') == 'egrag_adapted'
               else manifest['methods'].split(','))
    behaviors = manifest.get('faults', 'none,silent,selective,invalid_reference').split(',')
    expected = set()
    for index, task in enumerate(selected):
        for rep in range(manifest['replicates']):
            seed = manifest.get('seed', 20260921) + index * 100000 + rep * 10000
            for behavior in behaviors:
                fault = None if behavior == 'none' else (index+rep) % len(task['shards'])
                suppressed = sorted(task['schema']['slots'])[(index+rep) % len(task['schema']['slots'])]
                for method in methods:
                    if method == 'central' and behavior != 'none':
                        continue
                    expected.add((task['episode_id'], method, seed, behavior, fault, suppressed))
    return expected


def analyze(paths, tasks, budget=24576):
    compact, units = [], set()
    audit = Counter()
    groups = defaultdict(list)
    owner_requirements = {}
    identities, manifests = set(), []
    for path in paths:
        manifest = json.loads((path.parent / 'manifest.json').read_text(encoding='utf-8'))
        identities.add((manifest['model'], manifest['revision'], manifest['split']))
        if len(identities) != 1:
            raise ValueError('Models, revisions and study splits must be analyzed separately')
        manifests.append(manifest)
        expected = expected_units(manifest, tasks)
        observed = set()
        with path.open(encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                task = tasks[row['episode_id']]
                unit = (row['episode_id'], row['method'], row['seed'], row['fault_behavior'],
                        row['fault_owner'], row['suppressed_slot'])
                if unit in units:
                    raise ValueError('Duplicate model-specific experimental unit')
                units.add(unit)
                observed.add(unit)
                if row['status'] not in ('completed', 'call_budget', 'token_budget'):
                    raise ValueError('Unresolved experimental failure: ' + row['status'])
                if row['tokens'] > budget:
                    raise ValueError('Episode exceeds its common token budget')
                audit['episodes'] += 1
                if row['certificate']:
                    verifier = CertificateVerifier(task['schema'], task['records'])
                    if not verifier.replay(row['certificate']):
                        raise ValueError('Certificate replay failed')
                    audit['replayed_certificates'] += 1
                    audit['certificates_on_unsatisfiable_queries'] += int(not task['private']['satisfiable'])
                seen = set()
                zero_gain_tokens = repeat_tokens = 0
                costs = []
                for call in row['calls']:
                    audit['model_calls'] += 1
                    audit['parse_errors'] += bool(call['parse_error'])
                    accepted = [d for d in call['verification'] if d['accepted']]
                    slots = {d['slot'] for d in accepted}
                    ids = set(task['records']) if call['owner'] == 'central' else set(task['shards'][str(call['owner'])])
                    for d in call['verification']:
                        audit['proposed_claims'] += 1
                        audit['accepted_claims'] += bool(d['accepted'])
                        if d['accepted']:
                            correct = (d['record_id'] in task['private']['catalog'].get(d['slot'], [])
                                       and d['record_id'] in ids)
                            audit['false_accepted_claims'] += not correct
                    tokens = call['input_tokens'] + call['output_tokens']
                    if not slots - seen:
                        zero_gain_tokens += tokens
                        if slots:
                            repeat_tokens += tokens
                    seen.update(slots)
                    costs.append({'certificate_complete': call['certificate_complete'],
                                  'tokens_cumulative': call['tokens_cumulative']})
                if row['method'] == 'independent':
                    check = compare_frozen(task, row)
                    audit['frozen_equivalent_episodes'] += 1
                    audit['frozen_equivalent_prefixes'] += check['transitions']
                requirement_key = (row['episode_id'], row['fault_owner'])
                if requirement_key not in owner_requirements:
                    owner_requirements[requirement_key] = minimum_honest_owners(task, row['fault_owner'])
                slim = {k: v for k, v in row.items() if k not in ('calls', 'certificate')}
                slim.update(calls=costs, discovered_slots=len(seen),
                            relevant_slots=len(task['schema']['slots']),
                            minimum_honest_owners=owner_requirements[requirement_key],
                            zero_gain_tokens=zero_gain_tokens, repeat_only_tokens=repeat_tokens)
                compact.append(slim)
                groups[(row['method'], row['fault_behavior'])].append(slim)
        if observed != expected:
            raise ValueError(f'Workload coverage differs: missing={len(expected-observed)}, extra={len(observed-expected)}')
    table = []
    curves = []
    for (method, behavior), rows in sorted(groups.items()):
        positive = [r for r in rows if r['private_satisfiable']]
        clusters = defaultdict(list)
        for r in positive:
            clusters[r['source_run_id']].append(r)
        def equal_cluster(metric):
            return statistics.mean(statistics.mean(metric(r) for r in rs) for rs in clusters.values()) if clusters else None
        table.append({'method': method, 'fault_behavior': behavior,
                      'episodes': len(rows), 'positive_episodes': len(positive),
                      'positive_source_runs': len(clusters),
                      'valid_completions_positive': sum(r['certificate_replay'] for r in positive),
                      'completion': equal_cluster(lambda r: completion_at_tokens(r, budget)),
                      'restricted_tokens': equal_cluster(lambda r: restricted_cost(r, budget)),
                      'mean_calls_positive': equal_cluster(lambda r: len(r['calls'])),
                      'mean_tokens_positive': equal_cluster(lambda r: r['tokens']),
                      'repeat_only_tokens_positive': equal_cluster(lambda r: r['repeat_only_tokens']),
                      'zero_gain_tokens_positive': equal_cluster(lambda r: r['zero_gain_tokens']),
                      'negative_certificates': sum(r['certificate_replay'] for r in rows if not r['private_satisfiable']),
                      'statuses': dict(Counter(r['status'] for r in rows))})
        for b in [4096, 8192, 12288, 16384, 20480, 24576]:
            curves.append({'method': method, 'fault_behavior': behavior, 'budget': b,
                           'completion': equal_cluster(lambda r: completion_at_tokens(r, b))})
    contrasts = []
    methods = {r['method'] for r in compact}
    for right in ['static_fitted', 'marginal_greedy', 'remaining_uniform', 'independent', 'debate', 'egrag_adapted']:
        if {'progress', right} <= methods:
            for behavior in [b for b in ['none', 'silent', 'selective', 'invalid_reference']
                             if any(r['fault_behavior'] == b for r in compact)]:
                for metric, fn in [('completion', completion_at_tokens), ('restricted_tokens', restricted_cost)]:
                    contrasts.append({'left': 'progress', 'right': right, 'fault_behavior': behavior,
                        'metric': metric, 'primary': right in ('static_fitted', 'marginal_greedy') and metric == 'completion',
                        **paired_cluster_difference(compact, 'progress', right, behavior, budget, metric=fn)})
    model, revision, split = next(iter(identities))
    return {'model': model, 'revision': revision, 'split': split,
            'verified_workload_coverage': True, 'input_manifests': manifests,
            'audit': dict(audit), 'table': table, 'curves': curves, 'contrasts': contrasts,
            'interval_scope': 'Pointwise paired source-run bootstrap, not simultaneous significance tests'}, compact


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--episodes', nargs='+', required=True, type=Path)
    p.add_argument('--tasks', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    args = p.parse_args()
    tasks = {r['episode_id']: r for r in map(json.loads, args.tasks.read_text(encoding='utf-8').splitlines())}
    summary, rows = analyze(args.episodes, tasks)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    with (args.output / 'compact.jsonl').open('w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row) + '\n')
    print(json.dumps(summary['audit']))


if __name__ == '__main__':
    main()
