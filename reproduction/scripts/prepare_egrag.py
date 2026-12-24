"""Build owner-local EG-RAG advice using the pinned upstream implementation."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tasks', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--cache', required=True)
    p.add_argument('--dependencies', type=Path)
    args = p.parse_args()
    if args.dependencies:
        sys.path.insert(0, str(args.dependencies))
    sys.path.insert(0, str(ROOT / 'evidence/baselines/eg-rag/src'))
    from huggingface_hub import snapshot_download
    import torch
    torch.set_num_threads(2)
    from eg_rag import retrieval
    from eg_rag.nli import NLIClassifier
    from eg_rag.graph import build_evidence_graph, find_subgraphs_by_label, extract_clusters
    from eg_rag.prompts import create_qa_prompt

    args.output.mkdir(parents=True, exist_ok=True)
    plans = json.loads((ROOT / 'inputs/egrag_models.json').read_text())
    paths = {}
    for plan in plans:
        paths[plan['model']] = snapshot_download(
            plan['model'], revision=plan['revision'], cache_dir=args.cache,
            allow_patterns=['*.json', '*.txt', '*.safetensors'],
            ignore_patterns=['onnx/*', 'openvino/*'], max_workers=2)
    os.environ['HF_HUB_OFFLINE'] = '1'
    embed_path = paths['sentence-transformers/all-MiniLM-L6-v2']
    # Upstream creates an identical encoder on every retrieval call; retain one instance.
    embedder = retrieval.SentenceTransformer(embed_path, device='cpu')
    retrieval.SentenceTransformer = lambda *a, **kw: embedder
    nli = NLIClassifier(paths['FacebookAI/roberta-large-mnli'], device=torch.device('cpu'))
    tasks = [json.loads(line) for line in args.tasks.read_text().splitlines() if line]
    start = time.perf_counter()
    records = []

    def graph_advice(documents, query):
        sentences, scores, doc_ids = [], [], []
        for index, document in enumerate(documents):
            if not document.strip():
                continue
            selected, relevance = retrieval.extract_key_sentences(
                [document], query, model_name=embed_path, top_k=3, device=torch.device('cpu'))
            sentences.extend(selected)
            scores.extend(relevance)
            doc_ids.extend([index] * len(selected))
        graph = build_evidence_graph(sentences, scores, nli)
        clusters = {label: extract_clusters(graph, find_subgraphs_by_label(graph, label))
                    for label in ['contradiction', 'neutral', 'support']}
        return {'key_passages': [f'[{i}] ({s:.3f}) {t}' for i, s, t in zip(doc_ids, scores, sentences)],
                'clusters': clusters,
                'edges': [{'source': u, 'target': v, **d} for u, v, d in graph.edges(data=True)]}

    with (args.output / 'advice.jsonl').open('w') as stream:
        for task in tasks:
            for owner, ids in task['shards'].items():
                before = time.perf_counter()
                # One owner is one document; sentence text uses only that owner's public records.
                document = '\n'.join(json.dumps({'record_id': rid, **task['records'][rid]},
                                                ensure_ascii=False, separators=(',', ':')) + '.' for rid in ids)
                query = json.dumps(task['schema'], ensure_ascii=False, separators=(',', ':'))
                advice = graph_advice([document], query)
                row = {'episode_id': task['episode_id'], 'owner': int(owner), 'split': task['split'],
                       'advice': advice, 'preprocess_seconds': time.perf_counter() - before}
                stream.write(json.dumps(row) + '\n')
                stream.flush()
                records.append(row)
                (args.output / 'progress.json').write_text(json.dumps({
                    'job_id': 'aamas2027-07-egrag', 'phase': 'owner_local_graphs', 'status': 'running',
                    'completed': len(records), 'total': len(tasks) * 3, 'unit': 'graphs',
                    'updated_at': datetime.now(timezone.utc).isoformat()}))

    # Preserve a reference in the upstream natural-language QA interface, not the record adaptation.
    documents = ['The Eiffel Tower was completed in 1889 for the World\'s Fair.',
                 'The Eiffel Tower was finished in 1887 for a local exhibition.']
    query = 'When was the Eiffel Tower completed?'
    reference = graph_advice(documents, query)
    reference['messages'] = create_qa_prompt(query, documents, reference['key_passages'],
        reference['clusters']['contradiction'], reference['clusters']['neutral'], reference['clusters']['support'])
    (args.output / 'original_interface_reference.json').write_text(json.dumps(reference, indent=2))
    (args.output / 'manifest.json').write_text(json.dumps({
        'upstream_commit': '4ca0458cc98ff6e69dc786ebbde5907feea61609', 'models': plans,
        'top_k': 3, 'device': 'cpu', 'threads': 2, 'graphs': len(records),
        'compute_seconds': time.perf_counter() - start,
        'scope': 'Public owner-local records only; no private witnesses or model outcomes'}, indent=2))
    progress = json.loads((args.output / 'progress.json').read_text())
    progress.update(status='completed', updated_at=datetime.now(timezone.utc).isoformat())
    (args.output / 'progress.json').write_text(json.dumps(progress, indent=2))


if __name__ == '__main__':
    main()
