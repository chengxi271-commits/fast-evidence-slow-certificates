"""Run from reproduction/ in an extracted archive. CPU only."""
from pathlib import Path
import json,csv,math,subprocess,sys,tarfile,os,argparse,shutil
root=Path(__file__).resolve().parent
archive=root.parent
os.chdir(root)
cache=root/'computed'
cache.mkdir(exist_ok=True)
for v in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[v]='1'
def run(*args):
    subprocess.run([sys.executable,'-B',*map(str,args)],check=True,cwd=root)
def read(p):return json.loads(p.read_bytes())
def cmp(a,b,where):
    if isinstance(a,dict) and isinstance(b,dict):
        if a.keys()!=b.keys():raise ValueError((where,a.keys()^b.keys()))
        for k in a: cmp(a[k],b[k],where+'/'+k)
    elif isinstance(a,list) and isinstance(b,list):
        if len(a)!=len(b):raise ValueError(where+' length')
        for i,(x,y) in enumerate(zip(a,b)):cmp(x,y,f'{where}:{i}')
    elif a!=b:
        try:
            if math.isclose(float(a),float(b),rel_tol=1e-9,abs_tol=1e-9):return
        except (TypeError,ValueError):pass
        raise ValueError((where,a,b))
def check(*names):
    for name in names:
        def table(p):
            with p.open(encoding='utf-8-sig') as stream:return list(csv.DictReader(stream))
        path=Path(name+'.csv')
        cmp(table(cache/'data'/path),table(archive/'analyses/data'/path),name)
        print(name,'matched',flush=True)
def check_worst_choices(name,new,ref):
    from discovery.allocation import policy_table
    from discovery.exact import finite_budget
    from scripts.exact_illustrations import example_cases
    from scripts.exact_correlation_grid import worlds
    examples=dict(example_cases())
    fields=('family','fault_budget','heterogeneous','correlation')
    grids={tuple(k[x] for x in fields):p for k,p in worlds()}
    changed=0
    for x,y in zip(new,ref):
        choice=('fixed_faults','suppressed_blocker')
        if all(x.get(k)==y.get(k) for k in choice):continue
        illustration='case' in y
        p=examples[y['case']] if illustration else grids[tuple(y[k] for k in fields)]
        table=policy_table(p,y['method'])
        for source in (x,y):
            faults=frozenset(source['fixed_faults'])
            blocker=source['suppressed_blocker']
            if faults not in p.fault_sets() or blocker not in (p.blockers() if source['behavior']=='selective' else (0,)):
                raise ValueError('Invalid delivery condition')
            z=finite_budget(p,table,[y['budget']],faults,y['behavior'],blocker)[0]
            for k in ['survival','restricted_mean']:
                key=({'survival':'worst_survival','restricted_mean':'restricted_mean_at_that_scenario'}[k] if illustration else k)
                if not math.isclose(z[k],x[key],rel_tol=1e-11,abs_tol=1e-12):
                    raise ValueError('Changed scenario is not a numerical tie: '+key)
        for k in choice:
            x.pop(k); y.pop(k)
        changed+=1
    print(name,changed,'alternate worst choices verified against both scenarios',flush=True)
def exact():
    run('scripts/exact_illustrations.py')
    run('scripts/exact_correlation_grid.py','--output',cache/'exact_correlation_grid.json')
    for name,src in [('exact_illustrations',root/'results'),('exact_correlation_grid',cache)]:
        a,b=(read(d/(name+'.json')) for d in [src,archive/'results'])
        for obj in [a,b]:
            obj.pop('wall_seconds',None);obj.pop('created_at',None)
        check_worst_choices(name,a['rows'],b['rows'])
        cmp(a,b,name)
        print(name,'matched',flush=True)
    run('analyses/exact_study.py')
    run('analyses/hybrid_grid.py')
    check('crossing','grid_worlds','grid_summary','hybrid','hybrid_grid','hybrid_grid_summary','blocker_bounds','large_structured','noise_replicates','noise_summary')
    print('Local timings in computed/data/lp_timing.csv depend on hardware.')
def records():
    totals=[0,0]
    for n in (4,8):
        with tarfile.open(root/f'results/model_{n}b_results.tar.gz') as tf:
            for entry in tf:
                dirname,_,fn=entry.name.partition('/')
                if not entry.isfile() or '/' in fn or fn not in ('manifest.json','episodes.jsonl','calibration.json','calibration_calls.jsonl'):continue
                if dirname in (f'cross_owner_{n}b_test',f'cross_owner_{n}b_calibration'):
                    d=cache/f'cross_owner_{n}b_raw'/dirname
                elif dirname in (f'confirm_{n}b_v2',f'egrag_test_{n}b_v2'):
                    d=cache/dirname
                else:continue
                d.mkdir(exist_ok=True,parents=True)
                with tf.extractfile(entry) as f,(d/fn).open('wb') as o:shutil.copyfileobj(f,o)
        for part in ('original','two_owner'):
            if part=='original':
                paths=[cache/f'confirm_{n}b_v2/episodes.jsonl',cache/f'egrag_test_{n}b_v2/episodes.jsonl']
                tasks='results/tasks.jsonl';out=cache/f'analysis_{n}b'
            else:
                paths=[cache/f'cross_owner_{n}b_raw/cross_owner_{n}b_test/episodes.jsonl']
                tasks='results/cross_owner_tasks.jsonl';out=cache/f'cross_owner_{n}b_reanalysis'
            run('scripts/analyze_records.py','--episodes',*paths,'--tasks',tasks,'--output',out)
            a=read(out/'summary.json');a.pop('input_manifests')
            expected=read(archive/f'results/{part}_{n}b.json')
            cmp(a,expected,f'{part} {n}B')
            totals[0]+=a['audit']['episodes'];totals[1]+=a['audit']['replayed_certificates']
            print(part,n,'matched',flush=True)
    cmp(totals,[23472,5025],'original studies')
    run('analyses/record_study.py')
    run('analyses/structural.py')
    run('analyses/analyze_fallback.py')
    check('paired_intervals','owner_diagnostics','zero_diagnostics','baseline_reachability','calibration_support','fallback_cluster_counts','fallback_results')
    cmp(read(cache/'data/fallback_audit.json'),read(archive/'analyses/data/fallback_audit.json'),'fallback')
    print('23,472 original study episodes and 5,025 certificates. Separate control: 288 episodes and 35 certificates.',flush=True)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Use ordinary Python. The analysis scripts use assertions.')
    ap=argparse.ArgumentParser()
    ap.add_argument('--part',choices=['records','exact','all'],default='all')
    part=ap.parse_args().part
    run('replay_samples.py')
    if part in ('exact','all'):exact()
    if part in ('records','all'):records()

