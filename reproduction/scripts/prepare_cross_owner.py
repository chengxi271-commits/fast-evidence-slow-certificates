"""A controlled conjunction-only partition of the SAME retained source records.

Every record still has exactly two copies. Public predicate categories determine
the excluded owner, so no single owner sees all four required categories.
"""
import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from discovery.verify import matches, private_catalog
from discovery.controls import minimum_honest_owners

PARTITION_ID='two-owner-conjunction-v1'
OMITTED_OWNER={'ps_network':0,'ps_process':1,'reg_process':2,'reg_write':0}


def repartition(source):
    if source['family']!='conjunction':
        raise ValueError('This extension is defined only for the conjunction family')
    task=deepcopy(source)
    task['episode_id']=source['episode_id']+'/cross_owner_v1'
    task['schema']['query_id']=task['episode_id']
    task['partition_id']=PARTITION_ID
    task['original_episode_id']=source['episode_id']
    task['shards']={str(i):[] for i in range(3)}
    for ordinal,(rid,record) in enumerate(task['records'].items()):
        supported=[s for s,spec in task['schema']['slots'].items()
                   if matches(record,task['schema'].get('scope',[])) and matches(record,spec['conditions'])]
        if len(supported)>1:
            raise ValueError('The public record categories must be disjoint')
        excluded=OMITTED_OWNER[supported[0]] if supported else ordinal%3
        for owner in range(3):
            if owner!=excluded: task['shards'][str(owner)].append(rid)
    catalog=private_catalog(task['schema'],task['records'])
    satisfiable=any(all(catalog[s] for s in witness) for witness in task['schema']['any_of'])
    if satisfiable!=source['private']['satisfiable']:
        raise AssertionError('Changing ownership must not change the global source truth')
    requirements={str(f):minimum_honest_owners(task,f) for f in (None,0,1,2)}
    expected=2 if satisfiable else None
    if any(value!=expected for value in requirements.values()):
        raise AssertionError('Partition does not have the declared two-owner certificate property')
    task['private']={'catalog':catalog,'satisfiable':satisfiable,
                     'reachable_by_single_fault':{str(i):requirements[str(i)] is not None for i in range(3)}}
    return task,requirements


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--tasks',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    args=p.parse_args()
    originals=[json.loads(l) for l in args.tasks.read_text(encoding='utf-8').splitlines()]
    rows=[]; audit=[]
    for task in originals:
        if task['family']!='conjunction': continue
        new,requirements=repartition(task)
        rows.append(new)
        audit.append({'episode_id':new['episode_id'],'source_run_id':new['source_run_id'],
                      'split':new['split'],'satisfiable':new['private']['satisfiable'],
                      'minimum_honest_owners':requirements,
                      'record_counts':[len(new['shards'][str(i)]) for i in range(3)],
                      'original_record_counts':[len(task['shards'][str(i)]) for i in range(3)]})
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    report={'partition_id':PARTITION_ID,'tasks':len(rows),'by_split':dict(Counter(r['split'] for r in rows)),
            'positive_by_split':dict(Counter(r['split'] for r in rows if r['private']['satisfiable'])),
            'omitted_owner_by_public_predicate':OMITTED_OWNER,'audit':audit,
            'interpretation':'Controlled ownership extension, not a new domain or independent source population. Context composition changes and must be reported.'}
    args.output.with_suffix('.audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='audit'}))

if __name__=='__main__':main()
