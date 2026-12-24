"""Compute paired descriptive intervals, development support, policy-path audit, build job inputs."""
import json,csv,sys,zipfile,itertools,collections,statistics as st
from pathlib import Path
D=Path(__file__).resolve().parent;root=D.parent;sys.path.insert(0,str(root))
from exact_study import save,zdata
from discovery.analysis import paired_cluster_difference,completion_at_tokens
from discovery.runner import estimated_problem,possible_actions
from discovery.allocation import cut_game
from fallback import ZeroOnly,key
from discovery.prompts import model_request
from scripts.calibration_sensitivity import build_calibration
rbase=root/'computed'
def read(p):return list(map(json.loads,p.read_text(encoding='utf8').splitlines()))
def main():
    tasks={r['episode_id']:r for r in read(root/'results/cross_owner_tasks.jsonl')}
    cis=[];coverage=[];triggers=[];pool=[];dif=[];mechan=[];inputs={}
    for n in [4,8]:
        for part in ['original','two_owner']:
            p=(rbase/(f'analysis_{n}b' if part=='original' else f'cross_owner_{n}b_reanalysis'))/'compact.jsonl'
            rs=read(p);arch=zdata(f'{part}_{n}b')
            assert len(rs)==(10656 if part=='original' else 1080)
            tab={(r['method'],r['fault_behavior']):r for r in arch['table']}
            pairs=([('progress','independent'),('progress','egrag_adapted')] if part=='original' else [(m,'independent') for m in ('progress','static_fitted','residual_cut','marginal_greedy')])
            for left,right in pairs:
                for beh in ('none','silent','selective','invalid_reference') if part=='original' else ('none','silent','selective'):
                    out=paired_cluster_difference(rs,left,right,beh,24576)
                    l,r=tab[left,beh]['completion'],tab[right,beh]['completion']
                    assert out['clusters']==12 and abs(l-r-out['difference'])<1e-10
                    prev=next((c for c in arch['contrasts'] if (c['left'],c['right'],c['fault_behavior'],c['metric'])==(left,right,beh,'completion')),None)
                    if prev: assert out['interval95']==prev['interval95']
                    cis.append(dict(partition=part,model=n,left=left,right=right,condition=beh,positive_units=tab[left,beh]['positive_episodes'],clusters=out['clusters'],left_pct=100*l,right_pct=100*r,difference_pp=100*out['difference'],lo=100*out['interval95'][0],hi=100*out['interval95'][1],already_in_submission_json=bool(prev)))
        base=rbase/f'cross_owner_{n}b_raw'
        calrows=read(next(base.glob('**/calibration_calls.jsonl')))
        assert len(calrows)==120 and len({r['source_run_id'] for r in calrows})==8 and all(r['split']=='development' for r in calrows)
        cal=build_calibration(calrows)
        man=json.load(open(next(base.glob('*_test/manifest.json'))))
        assert cal==man['calibration_values']
        rep=next(iter(tasks.values()))
        prob=estimated_problem(rep,cal,1)
        for j,slot in enumerate(prob.atoms):
            counts=[sum(bool(r['mark']&(1<<j)) for r in calrows if r['action'].split(':')[1]==str(owner)) for owner in range(3)]
            coverage.append(dict(model=n,predicate=slot,owner0_hits=counts[0],owner1_hits=counts[1],owner2_hits=counts[2],calls_per_owner=40,owners_ever_hit=sum(bool(c) for c in counts),n_source_runs_ever_hit=len({r['source_run_id'] for r in calrows if r['mark']&(1<<j)})))
        raw=read(next(base.glob('**/episodes.jsonl')))
        units=[{k:r[k] for k in ('episode_id','seed','fault_behavior','method','fault_owner','suppressed_slot')} for r in raw if r['private_satisfiable'] and r['method'] in ('static_fitted','residual_cut') and r['fault_behavior'] in ('silent','selective')]
        assert len(units)==len(set(map(key,units)))==144
        inputs[f'units_{n}.json']=json.dumps(units)
        inputs[f'model_{n}.json']=json.dumps({k:man[k] for k in ('model','revision','calibration_values')})
        # Exact first-request availability: identical task, messages, decoding seed and allowance.
        cache={(r['episode_id'],json.dumps(c['input'],sort_keys=True),c['seed'],c['output_allowance']) for r in raw for c in r['calls']}
        for method,beh in itertools.product(('static_fitted','residual_cut','progress','independent'),('silent','selective','none')):
            sr=[r for r in raw if r['private_satisfiable'] and r['method']==method and r['fault_behavior']==beh]
            owner_count=[len({c['owner'] for c in r['calls']}) for r in sr]
            mechan.append(dict(model=n,method=method,condition=beh,episodes=len(sr),mean_distinct_owners=st.mean(owner_count),single_owner_episodes=owner_count.count(1),mean_calls=st.mean(len(r['calls']) for r in sr),multi_slot_first_calls=sum(len({v['slot'] for v in r['calls'][0]['verification'] if v['accepted']})>=2 for r in sr)))
            if method not in ('static_fitted','residual_cut') or beh=='none':continue
            seen=0;num=0;emp=0;hits=0
            for r in sr:
                task=tasks[r['episode_id']];ep=ZeroOnly(task,method,r['seed'],r['fault_owner'],beh,r['suppressed_slot'],24576,6,cal);mask=0
                emp+=ep.zero[0]
                for c in r['calls']:
                    num+=1;seen+=ep.zero[mask]
                    for v in c['verification']:
                        if v['accepted']: mask |=1<<prob.atoms.index(v['slot'])
                owner,focus=ep.choose_action()
                msg=model_request(task,owner,focus,[] if method=='residual_cut' else None)
                hits+=(r['episode_id'],json.dumps(msg,sort_keys=True),r['seed'],384) in cache
            triggers.append(dict(model=n,method=method,condition=beh,positive_episodes=len(sr),empty_state_zero=emp,logged_decisions=num,logged_zero=seen,exact_first_request_cached=hits,first_request_missing=len(sr)-hits))
    inputs['tasks.jsonl']='\n'.join(json.dumps(t) for t in tasks.values() if t['split']=='test' and t['private']['satisfiable'])+'\n'
    with zipfile.ZipFile(rbase/'fallback_job.zip','w',zipfile.ZIP_DEFLATED) as z:
        for fname in ['__init__','allocation','runner','llm','verify','model','prompts']:z.write(root/'discovery'/(fname+'.py'),'discovery/'+fname+'.py')
        z.write(D/'fallback.py','fallback.py')
        for p,s in inputs.items():z.writestr('inputs/'+p,s)
    save('paired_intervals',cis);save('calibration_support',coverage);save('zero_diagnostics',triggers);save('owner_diagnostics',mechan)
if __name__=='__main__':main()

