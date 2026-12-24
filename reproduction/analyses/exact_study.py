"""CPU analyses. The reference tables remain unchanged."""
import os
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[v]='1'
import sys,json,csv,math,statistics as st,time,platform
from collections import defaultdict
from pathlib import Path
D=Path(__file__).resolve().parent; ROOT=D.parent; sys.path.insert(0,str(ROOT)); OUT=ROOT/'computed/data';OUT.mkdir(exist_ok=True,parents=True)
import numpy as np, scipy
from scipy.integrate import quad
from scipy.special import gammaincc
from scipy.optimize import brentq
from discovery.model import Action,Problem
from discovery.exact import finite_budget
from discovery.allocation import policy_table,robust_progress,rate_characterization
from scripts.exact_correlation_grid import worlds

def save(name,rows):
    with (OUT/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def zdata(name):
    return json.loads((ROOT.parent/'results'/(name+'.json')).read_bytes())

def summary():
    data=zdata('exact_correlation_grid');book=defaultdict(dict)
    methods=['progress','static','residual_cut','remaining_uniform','marginal_greedy']
    for r in data['rows']:
        k=tuple(r[s] for s in ('family','fault_budget','heterogeneous','correlation','behavior','budget'))
        book[k][r['method']]=1-r['survival']
    assert len(book)==600 and len(data['rate_rows'])==60
    rows=[]
    for (*spec,),v in book.items():
        fam,f,h,c,beh,t=spec;top=max(v.values())
        rows.append(dict(family=fam,f=f,heterogeneous=h,rho=c,behavior=beh,budget=t,**v,delta_ps=v['progress']-v['static'],delta_rs=v['residual_cut']-v['static'],best_tied='|'.join(m for m in methods if top-v[m]<1e-9)))
    save('grid_worlds',rows)
    group=[]
    for beh in ('silent','selective'):
        for fam in ['all']+sorted({r['family'] for r in rows}):
            for t in (.5,1,2,4,8):
                rs=[r for r in rows if r['behavior']==beh and (r['family']==fam or fam=='all') and r['budget']==t]; diff=[r['delta_ps'] for r in rs]
                group.append(dict(behavior=beh,family=fam,budget=t,worlds=len(rs),progress_gt_static=sum(d>1e-9 for d in diff),tie=sum(abs(d)<=1e-9 for d in diff),progress_lt_static=sum(d< -1e-9 for d in diff),mean_delta_pp=100*st.mean(diff),min_delta_pp=100*min(diff),max_delta_pp=100*max(diff),mean_residual_minus_static_pp=100*st.mean(r['delta_rs'] for r in rs),**{m+'_best_including_ties':sum(m in r['best_tied'].split('|') for r in rs) for m in methods}))
    save('grid_summary',group)
def hybrid():
    k=4;M=1.2;r=1
    def S(t,tau):return math.exp(-r*min(t,tau))*gammaincc(k,M*max(0,t-tau))
    hs=[]
    for tau in (0,1,2,4,8,math.inf):
        for t in (.5,1,2,4,8,16,32,54,64):
            rm=quad(lambda u:S(u,tau),0,t,points=[tau] if 0<tau<t else [])[0]
            hs.append(dict(switch=tau,budget=t,completion=1-S(t,tau),survival=S(t,tau),restricted_mean=rm,mean=(1-math.exp(-r*tau))/r+math.exp(-r*tau)*k/M,exponent=r if math.isinf(tau) else M))
    fig=[q for q in zdata('exact_illustrations')['rows'] if q['case']=='deadline_reversal' and q['budget']==2 and q['method']=='progress'][0]
    assert abs(fig['worst_survival']-S(2,0))<1e-10
    tstar=brentq(lambda t:math.log(S(t,0))+r*t,20,100)
    save('hybrid',hs);save('crossing',[dict(t=tstar,failure=math.exp(-tstar))])
def robust_eval(true,pfit):
    pol=policy_table(pfit,'progress'); vals={}
    # For fixed silence with one failed owner; do not confuse with adversarial optimum.
    for fail in true.fault_sets():
        seq=finite_budget(true,pol,[2.,8.],fail,'silent')
        for a in seq: vals[a['budget']]=max(vals.get(a['budget'],0),a['survival'])
    g=min(sum(x*a.hit_rate(true.full & ~e) for x,a in zip(ws,true.actions) if a.owner not in F) for e,ws in pol.items() for F in true.fault_sets())
    return (1-vals[2.],1-vals[8.],g)
def noise():
    rng=np.random.default_rng(8412026); rows=[]; groups=[]
    for spec,p in worlds():
        if spec['family'] not in ('conjunction','alternatives') or not(spec['fault_budget']==1 and spec['heterogeneous'] and spec['correlation']==.5):continue
        oracle=robust_eval(p,p);b=rate_characterization(p)['adaptive'];assert abs(b-oracle[2])<1e-8
        for rep in range(64):
            z=rng.uniform(-1,1,len(p.actions)); u=rng.random((len(p.actions),128))
            for mode,level in [('oracle',0),('rate',.2),('rate',.5),('marks',8),('marks',32),('marks',128),('both_n8',.2)]:
                actions=[];eps=0
                for j,a in enumerate(p.actions):
                    lam=a.rate*(1+float(level)*z[j]) if mode in ('rate','both_n8') else a.rate
                    marks=a.marks
                    if mode in ('marks','both_n8'):
                        n=8 if mode=='both_n8' else level
                        pr=np.bincount(np.searchsorted(np.cumsum([v for _,v in marks]),u[j,:n]),minlength=len(marks))/n
                        marks=tuple((m,float(v)) for (m,_),v in zip(marks,pr))
                    new=Action(a.name,a.owner,lam,marks); actions.append(new)
                    eps=max(eps,max(abs(a.hit_rate(s)-new.hit_rate(s)) for s in range(1,p.full+1)))
                fit=Problem(p.atoms,p.witnesses,p.owners,p.fault_budget,tuple(actions))
                val=oracle if mode=='oracle' else robust_eval(p,fit)
                assert val[2]+1e-8>=max(0,b-2*eps)
                rows.append(dict(family=spec['family'],rep=rep,source=mode,level=level,complete2=val[0],complete8=val[1],honest_progress_floor=val[2],true_b=b,eps_max=eps,delta2_pp=(val[0]-oracle[0])*100,delta8_pp=(val[1]-oracle[1])*100))
        for mode,level in dict.fromkeys((s['source'],s['level']) for s in rows if s['family']==spec['family']):
            subset=[s for s in rows if (s['family'],s['source'],s['level'])==(spec['family'],mode,level)]
            groups.append(dict(family=spec['family'],source=mode,level=level,replicates=len(subset),**{k+'_'+stat:float(fn([s[k] for s in subset])) for k in ('complete2','complete8','delta2_pp','delta8_pp','honest_progress_floor','eps_max') for stat,fn in [('mean',np.mean),('p10',lambda vs:np.quantile(vs,.10)),('p90',lambda vs:np.quantile(vs,.90))]}))
    save('noise_replicates',rows);save('noise_summary',groups)
def bounds(p):
    # Explicit witness list. No blocker list or subset enumeration.
    rates={}
    def val(mask):
        if mask not in rates:rates[mask]=robust_progress(p,mask).value
        return rates[mask]
    one=[1<<j for j in range(len(p.atoms))]
    lo=max(min(val(s) for s in one if s&w) for w in p.witnesses)
    # Delete expensive singletons first, retaining a transversal.
    ub=p.full
    for s in sorted(one,key=lambda s:(-val(s),s)):
        if all((ub^s)&w for w in p.witnesses):ub^=s
    return lo,val(ub),ub,len(rates)
def scalable():
    rows=[]
    for spec,p in worlds():
        lo,hi,B,n=bounds(p);b=rate_characterization(p)['adaptive'];assert lo-1e-9<=b<=hi+1e-9
        rows.append(dict(**spec,lower=lo,upper=hi,exact=b,lp_targets=n,candidate_mask=B,bracket_width=hi-lo))
    save('blocker_bounds',rows)
    # 20 disjoint pair witnesses, exponential family of minimal blockers.
    m=40;n=20;ws=tuple(3<<(2*j) for j in range(n));full=(1<<m)-1
    p=Problem(tuple(map(str,range(m))),ws,3,1,tuple(Action(str(i),i,1.,((full,.5),(0,.5))) for i in range(3)))
    lo,hi,B,c=bounds(p);assert abs(lo-1/3)<1e-9 and abs(hi-lo)<1e-9
    g=next(p for s,p in worlds() if s['fault_budget']==1 and s['heterogeneous'])
    timings=[]
    for pr,target in [(g,g.full),(p,p.full)]:
        robust_progress(pr,target)
        for _ in range(100):
            start=time.perf_counter_ns(); robust_progress(pr,target); timings.append((len(pr.actions),time.perf_counter_ns()-start))
    save('lp_timing',[dict(actions=a,owners=3,faults=1,repeat=100,median_ms=np.median([v for j,v in timings if j==a])/1e6,p95_ms=np.quantile([v for j,v in timings if j==a],.95)/1e6) for a in sorted({a for a,_ in timings})])
    save('large_structured',[dict(atoms=m,witnesses=n,minimal_blockers=2**n,lower=lo,upper=hi,lp_targets=c)])
if __name__=='__main__':
    for fn in (summary,hybrid,scalable,noise):fn(); print(fn.__name__,'OK',flush=True)
    print(platform.platform(),sys.version,np.__version__,scipy.__version__)

