"""Out-of-example check: pre-specified suite of fixed switch times, no tuning."""
from exact_study import *
from discovery.exact import transient_generator
from scipy.linalg import expm
def main():
    reference=zdata('exact_correlation_grid')['rows']
    index={(r['family'],r['fault_budget'],r['heterogeneous'],r['correlation'],r['behavior'],r['budget'],r['method']):1-r['survival'] for r in reference}
    data=[]
    for spec,p in worlds():
        a=policy_table(p,'static');b=policy_table(p,'progress')
        for beh in ('silent','selective'):
            surv=defaultdict(list)
            for F in p.fault_sets():
                for B in p.blockers() if beh=='selective' else [0]:
                    A,states=transient_generator(p,a,F,beh,B);Q,check=transient_generator(p,b,F,beh,B);assert states==check
                    for t in (2,4,8):
                        for sw in (0,1,2,4,math.inf):
                            pa=expm(A*min(t,sw))[0]; pb=expm(Q*(t-min(t,sw)))
                            surv[t,sw].append(float((pa@pb).sum()))
            for (t,sw),v in surv.items():
                key=tuple(spec.values())+(beh,t)
                cp=1-max(v);s=index[key+('static',)];g=index[key+('progress',)]
                if sw==0 or sw>=t:assert abs(cp-(g if sw==0 else s))<1e-8
                data.append(dict(**spec,behavior=beh,budget=t,switch=sw,completion=cp,vs_static_pp=100*(cp-s),vs_progress_pp=100*(cp-g),vs_better_pure_pp=100*(cp-max(s,g))))
    save('hybrid_grid',data)
    rows=[]
    for beh in ('silent','selective'):
        for t in (2,4,8):
            for sw in (1,2,4):
                ds=[r['vs_better_pure_pp'] for r in data if (r['behavior'],r['budget'],r['switch'])==(beh,t,sw)]
                rows.append(dict(behavior=beh,budget=t,switch=sw,above_both=sum(d>1e-7 for d in ds),tie_better=sum(abs(d)<=1e-7 for d in ds),below_better=sum(d< -1e-7 for d in ds),average_delta_pp=st.mean(ds),min_delta_pp=min(ds),max_delta_pp=max(ds)))
    save('hybrid_grid_summary',rows)
if __name__=='__main__':main()

