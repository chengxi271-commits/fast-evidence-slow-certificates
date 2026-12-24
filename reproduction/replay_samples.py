"""Replay two original controlled certificates and two certificates under the tie rule."""
import json
from pathlib import Path
from discovery.verify import CertificateVerifier
root=Path(__file__).resolve().parent
def main():
    records={r['episode_id']:r for r in map(json.loads,(root/'results/cross_owner_tasks.jsonl').read_text(encoding='utf8').splitlines())}
    examples=json.loads((root/'examples/replay.json').read_text(encoding='utf8'))
    for row in examples:
        task=records[row['episode_id']]
        verifier=CertificateVerifier(task['schema'],task['records'])
        owners=set()
        for call in row['calls']:
            for atom in call['accepted']:
                if not verifier.submit(atom,set(task['shards'][str(call['owner'])]))['accepted']:
                    raise ValueError('A record does not support its slot or is unavailable to the owner.')
                owners.add(call['owner'])
        if len(owners)<2 or not verifier.replay(row['certificate']) or verifier.certificate()!=row['certificate']:
            raise ValueError('Certificate mismatch.')
        print(row['model'],row['policy'],row['condition'],len(owners),'owners, replay passed')
    if len(examples)!=4:raise ValueError('Expected four replay examples.')
if __name__=='__main__': main()

