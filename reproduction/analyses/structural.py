"""Reachability upper envelope for submitted baseline, generous legal replies, ignoring call/token limits."""
from record_study import *
from discovery.allocation import policy_table
from discovery.verify import private_catalog
from discovery.runner import allocation_to_call_probabilities
def main():
    tasks=read(root/'results/cross_owner_tasks.jsonl'); res=[]
    for n in (4,8):
        base=rbase/f'cross_owner_{n}b_raw';law=json.load(open(next(base.glob('**/calibration.json'))))
        for task in tasks:
            if task['split']!='test' or not task['private']['satisfiable']:continue
            p=estimated_problem(task,law,1);actions=possible_actions(task)
            catalog=private_catalog(task['schema'],task['records'])
            owner_masks=[sum(1<<i for i,s in enumerate(p.atoms) if set(task['shards'][str(o)])&set(catalog[s])) for o in range(3)]
            for method in ('static','residual_cut'):
                pol=policy_table(p,method);reachable={0};queue=[0];owners=set()
                while queue:
                    e=queue.pop()
                    if p.complete(e):continue
                    for prob,(o,focus) in zip(allocation_to_call_probabilities(p,pol[e]),actions):
                        if prob<=0:continue
                        owners.add(o); mask=owner_masks[o]
                        # All subsets of records' available predicates, EVEN for faulty owners.
                        for k in range(p.full+1):
                            if (k&mask)==k and e|k not in reachable:
                                reachable.add(e|k);queue.append(e|k)
                res.append(dict(model=n,method=method,episode_id=task['episode_id'],reachable_states=len(reachable),possible_owners='|'.join(map(str,sorted(owners))),any_complete=any(p.complete(e) for e in reachable)))
    save('baseline_reachability',res)
if __name__=='__main__':main()

