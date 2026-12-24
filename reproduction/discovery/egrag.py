"""Owner-local EG-RAG graph advice with the shared record verifier and budget."""
import json
from .runner import Episode


class EGRAGEpisode(Episode):
    def __init__(self, *args, advice, **kwargs):
        super().__init__(*args, **kwargs)
        if self.method != 'independent':
            raise ValueError('The EG-RAG adaptation uses the fixed owner cycle')
        self.advice = advice

    def request(self, backend, max_output=384):
        request = super().request(backend, max_output)
        if request is None:
            return None
        owner = request['owner']
        graph = self.advice[(self.task['episode_id'], owner)]['advice']
        payload = json.loads(request['messages'][1]['content'])
        payload['evidence_graph_advice'] = {
            'key_passages': graph['key_passages'], 'clusters': graph['clusters'],
            'instruction': 'Start with the highest-scoring key sentence, compare the key sentences '
                           'and relation clusters, and consult the supplied records. '
                           'Graph relations are advice; the public field conditions still determine support.'}
        request['messages'][1]['content'] = json.dumps(payload, ensure_ascii=False, separators=(',', ':'))
        prompt = backend.encode(request['messages'])
        remaining = min(max_output, self.token_budget - self.tokens - len(prompt),
                        backend.max_model_len - len(prompt))
        if remaining <= 0:
            self.status = 'context_limit' if len(prompt) >= backend.max_model_len else 'token_budget'
            return None
        request.update(prompt_token_ids=prompt, max_tokens=remaining)
        return request

    def result(self):
        row = super().result()
        row['method'] = 'egrag_adapted'
        row['auxiliary_graph_seconds'] = sum(
            self.advice[(self.task['episode_id'], owner)]['preprocess_seconds']
            for owner in {call['owner'] for call in self.calls})
        return row
