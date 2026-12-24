"""Run development calibration or live certificate episodes on a remote GPU."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from discovery.llm import VLLMBackend
from discovery.prompts import model_request, parse_atoms, response_schema, PROMPT_ID
from discovery.runner import Episode, possible_actions, run_batched, ALLOCATION_EXECUTION
from discovery.verify import CertificateVerifier


def write_progress(path, phase, completed, total, status='running'):
    path.write_text(json.dumps({'job_id': 'aamas2027-07-formal', 'phase': phase,
                               'status': status, 'completed': completed, 'total': total,
                               'unit': 'calls' if phase == 'calibration' else 'episodes',
                               'updated_at': datetime.now(timezone.utc).isoformat()}, indent=2), encoding='utf-8')


def calibrate(tasks, backend, output, batch_size, seed, resume=False):
    requests = []
    for index, task in enumerate(tasks):
        if task['split'] != 'development':
            raise ValueError('Calibration may only consume development tasks')
        for action_index, (owner, focus) in enumerate(possible_actions(task)):
            messages = model_request(task, owner, focus)
            tokens = backend.encode(messages)
            if len(tokens) + 384 > backend.max_model_len:
                raise ValueError(f"Calibration prompt exceeds context: {task['episode_id']}")
            requests.append({'prompt_token_ids': tokens, 'messages': messages, 'task': task,
                             'owner': owner, 'focus': focus, 'seed': seed + 1000 * index + action_index,
                             'max_tokens': 384, 'response_schema': response_schema(task, owner)})
    counts, costs = defaultdict(Counter), defaultdict(list)
    done = set()
    call_path = output / 'calibration_calls.jsonl'
    if resume and call_path.exists():
        for line in call_path.read_text(encoding='utf-8').splitlines():
            row = json.loads(line)
            key = (row['episode_id'], row['action'], row['seed'])
            if key in done:
                raise ValueError('Duplicate completed calibration call')
            done.add(key)
            counts[row['action']][row['mark']] += 1
            costs[row['action']].append(row['input_tokens'] + row['output_tokens'])
    total = len(requests)
    requests = [r for r in requests if (r['task']['episode_id'], f"{r['task']['family']}:{r['owner']}:{r['focus']}", r['seed']) not in done]
    with call_path.open('a' if resume else 'w', encoding='utf-8') as f:
        for start in range(0, len(requests), batch_size):
            batch = requests[start:start + batch_size]
            responses = backend.generate(batch)
            for request, response in zip(batch, responses):
                task, owner, focus = request['task'], request['owner'], request['focus']
                atoms, error = parse_atoms(response['text'])
                verifier = CertificateVerifier(task['schema'], task['records'])
                decisions = [verifier.submit(a, set(task['shards'][str(owner)])) for a in atoms]
                slots = sorted(task['schema']['slots'])
                mask = sum(1 << slots.index(s) for s in verifier.evidence)
                key = f"{task['family']}:{owner}:{focus}"
                counts[key][mask] += 1
                costs[key].append(response['input_tokens'] + response['output_tokens'])
                f.write(json.dumps({'episode_id': task['episode_id'], 'source_run_id': task['source_run_id'],
                                    'split': task['split'], 'action': key, 'seed': request['seed'],
                                    'input': request['messages'], **response, 'parse_error': error,
                                    'verification': decisions, 'mark': mask}) + '\n')
            f.flush()
            write_progress(output / 'progress.json', 'calibration', len(done) + start + len(batch), total)
    law = {key: {'samples': sum(counter.values()), 'marks': dict(counter),
                 'mean_tokens': sum(costs[key]) / len(costs[key])} for key, counter in counts.items()}
    (output / 'calibration.json').write_text(json.dumps(law, indent=2), encoding='utf-8')
    write_progress(output / 'progress.json', 'calibration', total, total, 'completed')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tasks', type=Path, required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--revision', required=True)
    p.add_argument('--cache', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--mode', choices=['calibrate', 'episodes'], required=True)
    p.add_argument('--split', choices=['development', 'pilot', 'test'], default='pilot')
    p.add_argument('--calibration', type=Path)
    p.add_argument('--methods', default='central,independent,vote,remaining_uniform,debate,static_fitted,marginal_greedy,progress,residual_cut')
    p.add_argument('--faults', default='none,silent,selective,invalid_reference')
    p.add_argument('--replicates', type=int, default=1)
    p.add_argument('--token-budget', type=int, default=24576)
    p.add_argument('--call-budget', type=int, default=6)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--seed', type=int, default=20260921)
    p.add_argument('--limit-tasks', type=int)
    p.add_argument('--max-model-len', type=int, default=16384)
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        raise ValueError('Use a fresh output directory; existing results are not overwritten')
    args.output.mkdir(parents=True, exist_ok=True)
    all_tasks = [json.loads(line) for line in args.tasks.read_text(encoding='utf-8').splitlines() if line]
    split = 'development' if args.mode == 'calibrate' else args.split
    tasks = [t for t in all_tasks if t['split'] == split]
    if args.limit_tasks:
        tasks = tasks[:args.limit_tasks]
    if not tasks:
        raise ValueError('No tasks selected')
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update(created_at=datetime.now(timezone.utc).isoformat(),
                  allocation_execution=ALLOCATION_EXECUTION,
                  prompt_id=PROMPT_ID, response_format='public-slot to visible-record pointer or null',
                  task_count=len(tasks), source_run_count=len({t['source_run_id'] for t in tasks}),
                  versions={name: importlib.metadata.version(name) for name in ['vllm', 'torch', 'transformers', 'numpy', 'scipy']},
                  decoding={'temperature': .7, 'top_p': .8, 'top_k': 20, 'max_output': 384, 'thinking': False})
    calibration = json.loads(args.calibration.read_text()) if args.calibration else None
    config['calibration_values'] = calibration
    manifest_path = args.output / 'manifest.json'
    if args.resume:
        previous = json.loads(manifest_path.read_text(encoding='utf-8'))
        for key, value in config.items():
            if key not in ('resume', 'created_at') and previous.get(key) != value:
                raise ValueError(f'Resume configuration differs: {key}')
    else:
        manifest_path.write_text(json.dumps(config, indent=2), encoding='utf-8')
    start = time.perf_counter()
    try:
        backend = VLLMBackend(args.model, args.revision, args.cache, args.max_model_len, args.batch_size)
        if args.mode == 'calibrate':
            calibrate(tasks, backend, args.output, args.batch_size, args.seed, args.resume)
        else:
            episodes = []
            for index, task in enumerate(tasks):
                for rep in range(args.replicates):
                    for behavior in args.faults.split(','):
                        fault = None if behavior == 'none' else (index + rep) % len(task['shards'])
                        suppressed = sorted(task['schema']['slots'])[(index + rep) % len(task['schema']['slots'])]
                        for method in args.methods.split(','):
                            # Centralized access is an information upper reference, not a faulty distributed owner.
                            if method == 'central' and behavior != 'none':
                                continue
                            episodes.append(Episode(task, method, args.seed + index * 100000 + rep * 10000,
                                                    fault, behavior, suppressed, args.token_budget,
                                                    args.call_budget, calibration))
            total = len(episodes)
            def unit_key(row):
                return (row['episode_id'], row['method'], row['seed'], row['fault_owner'],
                        row['fault_behavior'], row['suppressed_slot'])
            done = set()
            result_path = args.output / 'episodes.jsonl'
            if args.resume and result_path.exists():
                for line in result_path.read_text(encoding='utf-8').splitlines():
                    key = unit_key(json.loads(line))
                    if key in done:
                        raise ValueError('Duplicate completed episode')
                    done.add(key)
                episodes = [e for e in episodes if unit_key(e.result()) not in done]
            completed = len(done)
            with result_path.open('a' if args.resume else 'w', encoding='utf-8') as f:
                def on_finish(result):
                    nonlocal completed
                    f.write(json.dumps(result) + '\n')
                    f.flush()
                    completed += 1
                    write_progress(args.output / 'progress.json', 'live_episodes', completed, total)
                for start_index in range(0, len(episodes), args.batch_size):
                    run_batched(episodes[start_index:start_index + args.batch_size], backend, on_finish)
            write_progress(args.output / 'progress.json', 'live_episodes', completed, total, 'completed')
        (args.output / 'timing.json').write_text(json.dumps({'load_seconds': backend.load_seconds,
                                                           'total_seconds': time.perf_counter() - start}, indent=2))
    except Exception as exc:
        (args.output / 'failure.json').write_text(json.dumps({'type': type(exc).__name__, 'message': str(exc)}))
        write_progress(args.output / 'progress.json', args.mode, None, None, 'failed')
        raise


if __name__ == '__main__':
    main()
