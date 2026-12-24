"""Reconcile a predeclared implementation-correction grid with original records."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.analyze_records import expected_units
from discovery.runner import ALLOCATION_EXECUTION


def unit_key(row):
    return (row['episode_id'],row['method'],row['seed'],row['fault_behavior'],
            row['fault_owner'],row['suppressed_slot'])


def merge(original, replacements, tasks, output):
    original_manifest=json.loads((original.parent/'manifest.json').read_text(encoding='utf-8'))
    identity=lambda m:(m['model'],m['revision'],m['split'])
    expected_all=expected_units(original_manifest,tasks)
    new_rows={}; replacement_manifests=[]
    for path in replacements:
        manifest=json.loads((path.parent/'manifest.json').read_text(encoding='utf-8'))
        if identity(manifest)!=identity(original_manifest):
            raise ValueError('Replacement identity differs from original')
        for name in ('seed','replicates','token_budget','call_budget','max_model_len','decoding','prompt_id','calibration_values'):
            if manifest.get(name)!=original_manifest.get(name):
                raise ValueError('Correction changes frozen setting: '+name)
        if manifest.get('allocation_execution')!=ALLOCATION_EXECUTION:
            raise ValueError('Replacement uses the old allocation implementation')
        expected=expected_units(manifest,tasks)
        if not expected<=expected_all:
            raise ValueError('Replacement contains undeclared original units')
        observed=set()
        with path.open(encoding='utf-8') as stream:
            for line in stream:
                row=json.loads(line); key=unit_key(row)
                if key in observed or key in new_rows:
                    raise ValueError('Duplicate corrected unit')
                if row.get('allocation_execution')!=ALLOCATION_EXECUTION:
                    raise ValueError('Corrected row execution version missing')
                if row['status'] not in ('completed','call_budget','token_budget'):
                    raise ValueError('Unresolved corrected execution failure')
                observed.add(key); new_rows[key]=row
        if observed!=expected:
            raise ValueError('Corrected workload incomplete')
        replacement_manifests.append(manifest)
    model=original_manifest['model']
    expected_blocks={(method,condition) for method in ('progress','static_fitted','marginal_greedy','residual_cut')
                     for condition in ('silent','selective','invalid_reference')}
    if model.endswith('8B'):
        expected_blocks|={('static_fitted','none'),('residual_cut','none')}
    elif not model.endswith('4B'):
        raise ValueError('Backbone outside the frozen correction protocol')
    expected_replacements={key for key in expected_all if (key[1],key[3]) in expected_blocks}
    if set(new_rows)!=expected_replacements:
        raise ValueError('Replacement grid differs from the predeclared correction protocol')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Merged output must be a fresh directory')
    output.mkdir(parents=True,exist_ok=True)
    seen=set(); counts=Counter(); completion_changes=Counter(); changes=[]
    with original.open(encoding='utf-8') as src, (output/'episodes.jsonl').open('w',encoding='utf-8') as dst:
        for line in src:
            old=json.loads(line); key=unit_key(old)
            if key in seen: raise ValueError('Duplicate original unit')
            seen.add(key)
            if key in new_rows:
                row=dict(new_rows[key]); row['execution_provenance']='corrected-rerun-20260924'
                delta=int(bool(row['certificate_replay']))-int(bool(old['certificate_replay']))
                completion_changes[str(delta)]+=1
                counts['corrected']+=1
                changes.append({'episode_id':row['episode_id'],'method':row['method'],'condition':row['fault_behavior'],
                    'seed':row['seed'],'fault_owner':row['fault_owner'],
                    'old_completed':bool(old['certificate_replay']),'new_completed':bool(row['certificate_replay']),
                    'old_tokens':old['tokens'],'new_tokens':row['tokens']})
            else:
                row=dict(old); row['execution_provenance']='original-unchanged-policy-reused'
                counts['reused']+=1
            dst.write(json.dumps(row,ensure_ascii=False)+'\n')
    if seen!=expected_all:
        raise ValueError('Original workload incomplete')
    manifest=dict(original_manifest)
    manifest['execution_provenance']='predeclared-correction-merge'
    manifest['correction_manifests']=replacement_manifests
    manifest['correction_counts']=dict(counts)
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    report={'counts':dict(counts),'completion_transitions':dict(completion_changes),'changes':changes,
            'note':'Raw transitions only. Source-run weighted contrasts are recomputed by the scientific analyzer.'}
    (output/'correction_comparison.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--original',type=Path,required=True)
    p.add_argument('--replacements',type=Path,nargs='+',required=True)
    p.add_argument('--tasks',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    tasks={r['episode_id']:r for r in map(json.loads,args.tasks.read_text(encoding='utf-8').splitlines())}
    report=merge(args.original,args.replacements,tasks,args.output)
    print(json.dumps({k:v for k,v in report.items() if k!='changes'}))

if __name__=='__main__': main()
