"""Build record-grounded certificate tasks from the published SOCBED archive.

Run full preparation on the remote worker. --development-sample reads one small
Sigma file to inspect schema and certificate semantics without scanning raw logs.
"""

import argparse
import json
from pathlib import Path
import sys
import zipfile
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from discovery.verify import private_catalog, get_field


SLOTS = {
    'ps_process': {'description': 'A process-create record names powershell.exe.',
                   'conditions': [{'field': 'event.code', 'value': 1},
                                  {'field': 'process.name', 'value': 'powershell.exe'}]},
    'ps_network': {'description': 'A network-connection record names powershell.exe.',
                   'conditions': [{'field': 'event.code', 'value': 3},
                                  {'field': 'process.name', 'value': 'powershell.exe'}]},
    'reg_process': {'description': 'A process-create record names reg.exe.',
                    'conditions': [{'field': 'event.code', 'value': 1},
                                   {'field': 'process.name', 'value': 'reg.exe'}]},
    'reg_write': {'description': 'A registry-value-set record names reg.exe.',
                  'conditions': [{'field': 'event.code', 'value': 13},
                                 {'field': 'process.name', 'value': 'reg.exe'}]},
}

QUERIES = {
    'conjunction': [['ps_process', 'ps_network', 'reg_process', 'reg_write']],
    'alternatives': [['ps_process', 'ps_network'], ['reg_process', 'reg_write']],
    'shared_premise': [['ps_process', 'ps_network'], ['ps_process', 'reg_write']],
    'disjunction': [['ps_network'], ['reg_write']],
}


def compact_record(event):
    fields = ['@timestamp', 'host.name', 'event.code', 'event.action', 'process.name',
              'process.pid', 'process.entity_id', 'process.parent.name',
              'registry.path', 'registry.value', 'destination.ip', 'destination.port']
    out = {}
    for path in fields:
        value = get_field(event, path)
        if value is None:
            continue
        target = out
        keys = path.split('.')
        for key in keys[:-1]:
            target = target.setdefault(key, {})
        target[keys[-1]] = value
    return out


def tasks_for_run(member, rows):
    directory, filename = member.split('/')
    run_number = int(filename.removeprefix('sigma_').removesuffix('.jsonl'))
    run_id = f'{directory}/{run_number:02d}'
    split = 'development' if run_number <= 2 else 'pilot' if run_number <= 4 else 'test'
    records, provenance = {}, {}
    # A Sigma record can repeat an underlying event. Deduplicate by its recorded
    # source identity, not by a hash and not by the alert rule label.
    seen = set()
    for line_number, row in enumerate(rows, 1):
        e = row['event']
        identity = (get_field(e, 'winlog.computer_name'), get_field(e, 'winlog.channel'),
                    get_field(e, 'winlog.record_id'), e.get('@timestamp'))
        if identity in seen:
            continue
        seen.add(identity)
        rid = f'r{line_number:04d}'
        records[rid] = compact_record(e)
        provenance[rid] = {'archive_member': member, 'line_number': line_number,
                           'winlog_record_id': get_field(e, 'winlog.record_id'),
                           'winlog_channel': get_field(e, 'winlog.channel')}
    shards = {str(i): [] for i in range(3)}
    for ordinal, (rid, record) in enumerate(records.items()):
        code = get_field(record, 'event.code')
        primary = 0 if code == 1 else 1 if code == 3 else 2
        secondary = (primary + 1 + ordinal % 2) % 3
        shards[str(primary)].append(rid)
        shards[str(secondary)].append(rid)
    for family, clauses in QUERIES.items():
        selected = sorted({s for clause in clauses for s in clause})
        schema = {'query_id': f'{run_id}/{family}', 'rule_version': 'socbed-record-v1',
                  'description': 'Find a certificate for the stated combination of recorded events in this source run. '
                                 'This query concerns record occurrence, not malicious intent or causal attribution.',
                  'scope': [], 'slots': {s: SLOTS[s] for s in selected}, 'any_of': clauses}
        catalog = private_catalog(schema, records)
        satisfiable = any(all(catalog[s] for s in clause) for clause in clauses)
        reachable_by_fault = {}
        for fault in range(3):
            visible = {rid for owner, rids in shards.items() if int(owner) != fault for rid in rids}
            reachable_by_fault[str(fault)] = any(all(set(catalog[s]) & visible for s in clause) for clause in clauses)
        yield {'episode_id': schema['query_id'], 'source_run_id': run_id, 'split': split,
               'family': family, 'schema': schema, 'records': records, 'shards': shards,
               'provenance': provenance,
               'private': {'catalog': catalog, 'satisfiable': satisfiable,
                           'reachable_by_single_fault': reachable_by_fault}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--development-sample', action='store_true')
    args = parser.parse_args()
    tasks = []
    with zipfile.ZipFile(args.archive) as z:
        members = sorted(n for n in z.namelist() if '/sigma_' in n and n.endswith('.jsonl'))
        if args.development_sample:
            members = ['host1_bestpractice/sigma_01.jsonl']
        for member in members:
            with z.open(member) as f:
                rows = [json.loads(line) for line in f]
            tasks.extend(tasks_for_run(member, rows))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(''.join(json.dumps(t, ensure_ascii=False) + '\n' for t in tasks), encoding='utf-8')
    summary = {'kind': 'real_record_derived_tasks_not_attack_causality_labels',
               'created_at': datetime.now(timezone.utc).isoformat(),
               'runs': len(members), 'tasks': len(tasks),
               'satisfiable': sum(t['private']['satisfiable'] for t in tasks),
               'sample_only': args.development_sample,
               'source': 'https://github.com/fkie-cad/socbed-eval-acsac-2021',
               'split_rule': 'run indices 01-02 development; 03-04 pilot; 05-10 test, within every host/logging group',
               'selection': 'Published Sigma-selected event records; rule labels omitted from model input.'}
    args.output.with_suffix('.summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
