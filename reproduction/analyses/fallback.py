"""#841 zero-only control. Run in prepared job folder: python fallback.py 4|8"""
from pathlib import Path
import json,sys,os,platform,time
from importlib.metadata import version
D=Path(__file__).resolve().parent
if not (D/'discovery').exists():sys.path.insert(0,str(D.parent))
from discovery.runner import Episode,allocation_to_call_probabilities,possible_actions,run_batched
from discovery.allocation import cut_game
from discovery.llm import VLLMBackend
class ZeroOnly(Episode):
    def __post_init__(self):
        super().__post_init__();self.zero={}
        for state in self.call_table:
            relevant=0 if self.method=='static_fitted' else state
            v=cut_game(self.problem,self.problem.blockers(relevant)).value
            self.zero[state]=(v<=1e-12)
            if self.zero[state]:
                # Uniform over all 15 owner-focus ACTIONS in call space (not resource space).
                self.call_table[state]=(1/len(self.problem.actions),)*len(self.problem.actions)
        self.choices=[]
    def choose_action(self):
        e=sum(1<<j for j,slot in enumerate(self.problem.atoms) if self.verifier.evidence.get(slot))
        a=super().choose_action();self.choices.append((e,self.zero[e],a));return a
def key(r):return (r['episode_id'],r['method'],r['seed'],r['fault_behavior'],r['fault_owner'],r['suppressed_slot'])
def main(size):
    from huggingface_hub import snapshot_download
    files=D/'inputs';info=json.loads((files/f'model_{size}.json').read_text())
    out=D/f'out_{size}';out.mkdir(exist_ok=True);cache=str(D/'models')
    tasks={t['episode_id']:t for t in map(json.loads,(files/'tasks.jsonl').read_text().splitlines())}
    us=json.loads((files/f'units_{size}.json').read_text())
    assert len(set(map(key,us)))==len(us)==144
    cal=info['calibration_values']
    result=out/'episodes.jsonl';done={}
    if result.exists():done={key(r):r for r in map(json.loads,result.read_text().splitlines())}
    if len(done)==len(us):return
    snapshot_download(info['model'],revision=info['revision'],cache_dir=cache,allow_patterns=['*.json','*.safetensors','*.model','*.txt','*.jinja'])
    bk=VLLMBackend(info['model'],info['revision'],cache,max_model_len=16384,max_num_seqs=8)
    (out/'manifest.json').write_text(json.dumps(dict(model=info['model'],revision=info['revision'],method='zero-only-uniform-call-v1',versions={k:version(k) for k in ('vllm','torch','transformers','scipy','numpy')},host=platform.platform(),units=len(us),seed_source='paired archived full unit keys',threshold=1e-12,calibration=cal),indent=2))
    es=[ZeroOnly(tasks[r['episode_id']],r['method'],r['seed'],r['fault_owner'],r['fault_behavior'],r['suppressed_slot'],24576,6,cal) for r in us if key(r) not in done]
    with result.open('a') as f:
        def finish(r):
            assert r['status']!='context_limit' and (not r['certificate'] or r['certificate_replay'])
            assert key(r) not in done
            done[key(r)]=True;f.write(json.dumps(r)+'\n');f.flush()
        for i in range(0,len(es),8):
            run_batched(es[i:i+8],bk,finish);print('episodes',len(done),'/',len(us),flush=True)
    assert set(done)==set(map(key,us))
if __name__=='__main__':main(sys.argv[1])

