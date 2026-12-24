"""Local audit of real model transcripts with frozen matched units, before publishing numbers."""
from record_study import *
from discovery.verify import CertificateVerifier
from discovery.analysis import restricted_cost
def analyze(models=(4,8)):
    from exact_study import OUT
    tasks={t['episode_id']:t for t in read(root/'results/cross_owner_tasks.jsonl')}
    final=[];cluster=[];qc=[]
    for n in models:
        cloud=D/'gpu'/f'out_{n}';raw=read(cloud/'episodes.jsonl')
        archive=read(next((rbase/f'cross_owner_{n}b_raw').glob('**/episodes.jsonl')))
        controls={key(r):r for r in archive if r['private_satisfiable'] and r['fault_behavior'] in ('silent','selective') and r['method'] in ('static_fitted','residual_cut')}
        assert len(raw)==len(controls)==144 and set(map(key,raw))==set(controls)
        man=json.loads((cloud/'manifest.json').read_text());cal=man['calibration']
        assert cal==json.load(open(next((rbase/f'cross_owner_{n}b_raw').glob('**/calibration.json'))))
        triggers=collections.Counter()
        for r in raw:
            t=tasks[r['episode_id']];ep=ZeroOnly(t,r['method'],r['seed'],r['fault_owner'],r['fault_behavior'],r['suppressed_slot'],24576,6,cal)
            assert r['status'] in ('completed','token_budget','call_budget') and len(r['calls'])<=6 and r['tokens']<=24576
            for c in r['calls']:
                mask=sum(1<<j for j,s in enumerate(ep.problem.atoms) if ep.verifier.evidence.get(s))
                triggers[(r['method'],r['fault_behavior'],ep.zero[mask])]+=1
                owner,focus=ep.choose_action()
                assert (owner,focus)==(c['owner'],c['focus'])
                fb=ep.visible_evidence if r['method']=='residual_cut' else None
                assert c['input']==model_request(t,owner,focus,fb) and c['seed']==r['seed']+1009*len(ep.calls)
                req={'owner':owner,'focus':focus,'max_tokens':c['output_allowance'],'seed':c['seed'],'messages':c['input']}
                ep.accept(req,{k:c[k] for k in ('text','input_tokens','output_tokens','finish_reason')})
                generated=ep.calls[-1]
                assert all(c[k]==generated[k] for k in ('delivered','verification','tokens_cumulative','certificate_complete'))
            assert ep.verifier.certificate()==r['certificate'] and r['certificate_replay']==bool(r['certificate']) and (not r['certificate'] or ep.verifier.replay(r['certificate']))
            assert (r['status']=='completed')==bool(r['certificate'])
        qc.append(dict(model=n,episodes=len(raw),verified=sum(r['certificate_replay'] for r in raw),calls=sum(len(r['calls']) for r in raw),versions=man['versions']))
        for method,beh in itertools.product(('static_fitted','residual_cut'),('silent','selective')):
            group=[r for r in raw if (r['method'],r['fault_behavior'])==(method,beh)]
            orig=[controls[key(r)] for r in group]
            assert len(group)==36
            paired=[dict(r,method='uniform_if_zero') for r in group]+orig
            out=paired_cluster_difference(paired,'uniform_if_zero',method,beh,24576)
            indep=[r for r in archive if r['private_satisfiable'] and r['method']=='independent' and r['fault_behavior']==beh]
            oi=paired_cluster_difference([dict(r,method='uniform_if_zero') for r in group]+indep,'uniform_if_zero','independent',beh,24576)
            final.append(dict(model=n,method=method,condition=beh,successes=sum(r['certificate_replay'] for r in group),total=36,baseline_successes=sum(r['certificate_replay'] for r in orig),clusters=out['clusters'],delta_pp=100*out['difference'],lo_pp=100*out['interval95'][0],hi_pp=100*out['interval95'][1],zero_calls=triggers[method,beh,True],positive_objective_calls=triggers[method,beh,False],mean_restricted_tokens=st.mean(restricted_cost(r,24576) for r in group),vs_independent_pp=100*oi['difference'],vs_independent_lo=100*oi['interval95'][0],vs_independent_hi=100*oi['interval95'][1]))
            for run in sorted({r['source_run_id'] for r in group}):
                cluster.append(dict(model=n,method=method,condition=beh,source_run_id=run,successes=sum(r['certificate_replay'] for r in group if r['source_run_id']==run),total=3))
    if tuple(models)==(4,8):
        save('fallback_results',final);save('fallback_cluster_counts',cluster);(OUT/'fallback_audit.json').write_text(json.dumps(qc,indent=2))
    return final
if __name__=='__main__':analyze()

