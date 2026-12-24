"""Evaluate deterministic ceilings, collaboration need, and frozen readouts."""
import argparse,json
from pathlib import Path
from collections import Counter
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from discovery.controls import minimum_honest_owners,deterministic_cycle,compare_frozen

p=argparse.ArgumentParser()
p.add_argument('--tasks',required=True)
p.add_argument('--episodes')
p.add_argument('--output',required=True)
a=p.parse_args()
tasks={t['episode_id']:t for t in map(json.loads,Path(a.tasks).read_text(encoding='utf-8').splitlines())}
rows=[]
for task in tasks.values():
    for fault in [None,*range(len(task['shards']))]:
        rows.append({'episode_id':task['episode_id'],'source_run_id':task['source_run_id'],
                     'split':task['split'],'family':task['family'],'fault_owner':fault,
                     'minimum_honest_owners':minimum_honest_owners(task,fault),
                     **deterministic_cycle(task,fault)})
frozen=[]
if a.episodes:
    for row in map(json.loads,Path(a.episodes).read_text(encoding='utf-8').splitlines()):
        if row['method']=='independent':
            frozen.append({'episode_id':row['episode_id'],'fault_behavior':row['fault_behavior'],
                           **compare_frozen(tasks[row['episode_id']],row)})
result={'kind':'deterministic_record_controls_not_language_model_performance',
        'scope':'owner-cycle scan with full silence for the specified owner; different compute technology from LLM calls',
        'rows':rows,'frozen_readout_checks':frozen,
        'honest_owner_requirement_counts':dict(Counter(str(r['minimum_honest_owners']) for r in rows))}
Path(a.output).write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps({'structural_cases':len(rows),'frozen_episodes':len(frozen),
                  'owner_requirements':result['honest_owner_requirement_counts']}))
