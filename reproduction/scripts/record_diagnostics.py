"""Full family-level completion, cost and primitive-slot discovery summaries."""
import argparse
from collections import defaultdict
import csv
import io
import json
from pathlib import Path
import statistics
import tarfile


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--archives', required=True, nargs=2, type=Path)
    p.add_argument('--output', required=True, type=Path)
    args = p.parse_args()
    rows = []
    for archive_path in args.archives:
        with tarfile.open(archive_path) as archive:
            summary_member = next(m for m in archive.getmembers() if m.name.endswith('/summary.json'))
            summary = json.load(archive.extractfile(summary_member))
            compact_name = summary_member.name.replace('/summary.json', '/compact.jsonl')
            groups = defaultdict(list)
            for line in archive.extractfile(compact_name):
                r = json.loads(line)
                groups[(r['family'], r['method'], r['fault_behavior'])].append(r)
            for (family, method, fault), group in sorted(groups.items()):
                clusters = defaultdict(list)
                for r in group:
                    if r['private_satisfiable']:
                        clusters[r['source_run_id']].append(r)
                def avg(fn):
                    return statistics.mean(statistics.mean(fn(r) for r in rs) for rs in clusters.values())
                def cost(r):
                    hits = [c['tokens_cumulative'] for c in r['calls'] if c['certificate_complete']]
                    return hits[0] if hits else r['token_budget']
                rows.append({'model': summary['model'], 'family': family, 'method': method, 'fault_behavior': fault,
                    'positive_episodes': sum(r['private_satisfiable'] for r in group), 'positive_source_runs': len(clusters),
                    'completion': avg(lambda r: float(r['certificate_replay'])),
                    'restricted_tokens': avg(cost), 'mean_spent_tokens': avg(lambda r: r['tokens']),
                    'mean_calls': avg(lambda r: len(r['calls'])),
                    'primitive_slot_recall': avg(lambda r: r['discovered_slots']/r['relevant_slots']),
                    'repeat_only_tokens': avg(lambda r: r['repeat_only_tokens']),
                    'zero_gain_tokens': avg(lambda r: r['zero_gain_tokens']),
                    'negative_episodes': sum(not r['private_satisfiable'] for r in group),
                    'negative_certificates': sum(r['certificate_replay'] for r in group if not r['private_satisfiable'])})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({'family_method_condition_rows': len(rows)}))


if __name__ == '__main__':
    main()
