"""Deterministic record and frozen-transcript controls."""
from itertools import combinations
from .verify import matches, CertificateVerifier


def scan_visible_records(task, owner):
    ids=list(task['records']) if owner=='central' else task['shards'][str(owner)]
    atoms=[]
    for slot,spec in task['schema']['slots'].items():
        for rid in ids:
            record=task['records'][rid]
            if matches(record,task['schema'].get('scope',[])) and matches(record,spec['conditions']):
                atoms.append({'slot':slot,'record_id':rid})
                break
    return atoms


def minimum_honest_owners(task, fault_owner=None):
    owners=[i for i in range(len(task['shards'])) if i!=fault_owner]
    supports={i:{a['slot'] for a in scan_visible_records(task,i)} for i in owners}
    for size in range(1,len(owners)+1):
        for group in combinations(owners,size):
            slots=set().union(*(supports[i] for i in group))
            if any(set(clause)<=slots for clause in task['schema']['any_of']):
                return size
    return None


def deterministic_cycle(task,fault_owner=None):
    verifier=CertificateVerifier(task['schema'],task['records'])
    calls=0
    records_read=0
    for owner in range(len(task['shards'])):
        calls+=1
        records_read+=len(task['shards'][str(owner)])
        proposals=scan_visible_records(task,owner)
        if owner!=fault_owner:
            for atom in proposals:verifier.submit(atom,set(task['shards'][str(owner)]))
        if verifier.complete():break
    cert=verifier.certificate()
    return {'completed':bool(cert),'calls':calls,'record_exposures':records_read,
            'certificate_replay':bool(cert and verifier.replay(cert))}


def compare_frozen(task,row):
    verifier=CertificateVerifier(task['schema'],task['records'])
    checkpoint=set()
    for call in row['calls']:
        owner=call['owner']
        ids=set(task['records']) if owner=='central' else set(task['shards'][str(owner)])
        for atom in call['delivered']:
            accepted=verifier.submit(atom,ids)
            if accepted['accepted']:checkpoint.add((atom['slot'],atom['record_id']))
        union={(s,rid) for s,ids in verifier.evidence.items() for rid in ids}
        copied=set(list(sorted(checkpoint)))
        checkpoint_complete=any(all(any(s==slot for s,_ in copied) for slot in clause)
                                for clause in task['schema']['any_of'])
        if copied!=union or checkpoint_complete!=verifier.complete():
            raise AssertionError('Lossless checkpoint and verified union diverged')
    return {'transitions':len(row['calls']),'records':len(checkpoint),'complete':verifier.complete()}
