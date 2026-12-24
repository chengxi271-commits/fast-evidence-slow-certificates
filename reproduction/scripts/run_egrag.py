"""Run the source-grounded EG-RAG adaptation under the frozen record contract."""
import argparse
import json
from pathlib import Path
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from discovery.egrag import EGRAGEpisode
from discovery.runner import run_batched
from discovery.llm import VLLMBackend


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tasks', required=True, type=Path)
    p.add_argument('--advice', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--model', required=True)
    p.add_argument('--revision', required=True)
    p.add_argument('--cache', required=True)
    p.add_argument('--split', choices=['pilot', 'test'], required=True)
    p.add_argument('--replicates', type=int, required=True)
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    tasks = [json.loads(s) for s in args.tasks.read_text().splitlines() if s]
    tasks = [t for t in tasks if t['split'] == args.split]
    advice = {(r['episode_id'], r['owner']): r for r in
              map(json.loads, (args.advice / 'advice.jsonl').read_text().splitlines())}
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != 'resume'}
    config.update(method='egrag_adapted', response_protocol='record-map-v2',
                  graph_manifest=json.loads((args.advice / 'manifest.json').read_text()),
                  token_budget=24576, call_budget=6, context=16384,
                  auxiliary_cost='Measured separately; not equal total inference compute',
                  original_prompt='QA relation advice adapted to public record-pointer response')
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        raise ValueError('Use a fresh output directory or resume an unchanged manifest')
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / 'manifest.json'
    if args.resume and json.loads(manifest.read_text()) != config:
        raise ValueError('Changed EG-RAG resume configuration')
    manifest.write_text(json.dumps(config, indent=2))
    start = time.perf_counter()
    backend = VLLMBackend(args.model, args.revision, args.cache)

    # Test only prompt capacity here, not test-set outcomes or method selection.
    max_input = 0
    for task in tasks:
        e = EGRAGEpisode(task, 'independent', 20260921, advice=advice)
        for owner in range(len(task['shards'])):
            e.calls = [None] * owner
            request = e.request(backend)
            if request is None:
                raise ValueError('EG-RAG context/budget preflight failed: ' + task['episode_id'])
            max_input = max(max_input, len(request['prompt_token_ids']))
    (args.output / 'context_preflight.json').write_text(json.dumps({'max_input_tokens': max_input,
                                                                 'context': 16384, 'max_output': 384}))
    episodes = []
    for index, task in enumerate(tasks):
        for rep in range(args.replicates):
            for behavior in ['none', 'silent', 'selective', 'invalid_reference']:
                fault = None if behavior == 'none' else (index + rep) % len(task['shards'])
                suppressed = sorted(task['schema']['slots'])[(index + rep) % len(task['schema']['slots'])]
                episodes.append(EGRAGEpisode(task, 'independent', 20260921 + index * 100000 + rep * 10000,
                                fault, behavior, suppressed, advice=advice))
    total = len(episodes)
    def key(row):
        return row['episode_id'], row['seed'], row['fault_behavior'], row['fault_owner'], row['suppressed_slot']
    result_path = args.output / 'episodes.jsonl'
    done = set()
    if args.resume and result_path.exists():
        for line in result_path.read_text().splitlines():
            unit = key(json.loads(line))
            if unit in done:
                raise ValueError('Duplicate EG-RAG completed unit')
            done.add(unit)
        episodes = [e for e in episodes if key(e.result()) not in done]
    completed = len(done)
    def progress(status):
        (args.output / 'progress.json').write_text(json.dumps({
            'job_id': 'aamas2027-07-egrag', 'phase': args.split, 'status': status,
            'completed': completed, 'total': total, 'unit': 'episodes',
            'updated_at': datetime.now(timezone.utc).isoformat()}))
    with result_path.open('a' if args.resume else 'w') as stream:
        def finish(row):
            nonlocal completed
            stream.write(json.dumps(row) + '\n')
            stream.flush()
            completed += 1
            progress('running')
        for offset in range(0, len(episodes), 8):
            run_batched(episodes[offset:offset + 8], backend, finish)
    # Same backbone, upstream QA template and full documents, without the record grammar.
    reference = json.loads((args.advice / 'original_interface_reference.json').read_text())
    prompt = backend.encode(reference['messages'])
    params = backend.sampling_type(temperature=.7, top_p=.8, top_k=20, seed=20260921, max_tokens=384)
    output = backend.engine.generate([{'prompt_token_ids': prompt}], params, use_tqdm=False)[0]
    reference.update(answer=output.outputs[0].text, input_tokens=len(prompt),
                     output_tokens=len(output.outputs[0].token_ids), model=args.model, revision=args.revision,
                     scope='Original QA-interface smoke reference, not a benchmark reproduction')
    (args.output / 'original_interface_reference.json').write_text(json.dumps(reference, indent=2))
    (args.output / 'timing.json').write_text(json.dumps({'total_seconds': time.perf_counter() - start,
                                                       'load_seconds': backend.load_seconds}))
    progress('completed')


if __name__ == '__main__':
    main()
