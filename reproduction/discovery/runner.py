"""Live evidence-feedback episodes with a common verifier and explicit budgets."""

from dataclasses import dataclass, field
from collections import Counter, defaultdict
import random
import json

from .model import Action, Problem
from .allocation import policy_table
from .prompts import model_request, parse_atoms, response_schema
from .verify import CertificateVerifier

ALLOCATION_EXECUTION = 'resource-share-to-call-probability-v1'


def allocation_to_call_probabilities(problem, resource_shares):
    """Execute fitted resource shares using whole calls with unequal mean costs.

    Estimated action rates are 1000 / mean_tokens. Thus call probabilities
    are proportional to x_a / mean_tokens_a, not to resource shares x_a.
    This realizes shares in the fixed-mean-cost approximation, not exactly
    within a finite episode with changing prompts and realized costs.
    """
    weights = [share * action.rate for share, action in zip(resource_shares, problem.actions)]
    total = sum(weights)
    return tuple(weight / total for weight in weights)


def possible_actions(task):
    return [(owner, focus) for owner in range(len(task['shards']))
            for focus in ['all'] + sorted(task['schema']['slots'])]


def estimated_problem(task, calibration, fault_budget):
    slots = tuple(sorted(task['schema']['slots']))
    clauses = tuple(sum(1 << slots.index(s) for s in clause) for clause in task['schema']['any_of'])
    actions = []
    for owner, focus in possible_actions(task):
        key = f"{task['family']}:{owner}:{focus}"
        entry = calibration[key]
        samples = entry['samples']
        # No hidden record labels are used in an allocation decision.
        marks = tuple((int(mask), count / samples) for mask, count in entry['marks'].items())
        actions.append(Action(key, owner, 1000 / entry['mean_tokens'], marks))
    return Problem(slots, clauses, len(task['shards']), fault_budget, tuple(actions))


@dataclass
class Episode:
    task: dict
    method: str
    seed: int
    fault_owner: int | None = None
    fault_behavior: str = 'none'
    suppressed_slot: str | None = None
    token_budget: int = 24576
    call_budget: int = 6
    calibration: dict | None = None
    calls: list = field(default_factory=list)
    tokens: int = 0
    status: str = 'running'

    def __post_init__(self):
        self.verifier = CertificateVerifier(self.task['schema'], self.task['records'])
        self.rng = random.Random(self.seed)
        self.votes = defaultdict(set)
        self.table = None
        self.call_table = None
        if self.method in ('progress', 'residual_cut', 'static_fitted', 'marginal_greedy'):
            if self.calibration is None:
                raise ValueError('Fitted scheduling requires development-only calibration')
            self.problem = estimated_problem(self.task, self.calibration, int(self.fault_owner is not None))
            name = 'static' if self.method == 'static_fitted' else self.method
            self.table = policy_table(self.problem, name)
            self.call_table = {mask: allocation_to_call_probabilities(self.problem, shares)
                               for mask, shares in self.table.items()}

    @property
    def visible_evidence(self):
        return [{'slot': s, 'record_id': rid} for s, ids in sorted(self.verifier.evidence.items())
                for rid in sorted(ids)]

    def completed(self):
        if self.method == 'vote':
            return any(all(len(self.votes[s]) >= 2 for s in clause) for clause in self.task['schema']['any_of'])
        return self.verifier.complete()

    def choose_action(self):
        if self.method == 'central':
            return 'central', 'all'
        if self.method in ('independent', 'vote', 'debate'):
            return len(self.calls) % len(self.task['shards']), 'all'
        missing = sorted(set(self.task['schema']['slots']) - self.verifier.evidence.keys())
        if self.method == 'remaining_uniform':
            return self.rng.randrange(len(self.task['shards'])), self.rng.choice(missing) if missing else 'all'
        if self.table is not None:
            mask = sum(1 << i for i, s in enumerate(self.problem.atoms) if self.verifier.evidence.get(s))
            j = self.rng.choices(range(len(self.problem.actions)), weights=self.call_table[mask])[0]
            return possible_actions(self.task)[j]
        raise ValueError(f'Unknown episode method: {self.method}')

    def request(self, backend, max_output=384):
        if self.completed():
            self.status = 'completed'
            return None
        if len(self.calls) >= self.call_budget:
            self.status = 'call_budget'
            return None
        owner, focus = self.choose_action()
        feedback = self.visible_evidence if self.method in ('remaining_uniform', 'progress', 'residual_cut', 'marginal_greedy') else None
        messages = model_request(self.task, owner, focus, feedback)
        if self.method == 'debate' and len(self.calls) >= len(self.task['shards']):
            n = len(self.task['shards'])
            round_start = (len(self.calls) // n - 1) * n
            previous = self.calls[round_start:round_start + n]
            own = next(c for c in previous if c['owner'] == owner)
            peers = [{'owner': c['owner'], 'proposals': c['delivered']} for c in previous if c['owner'] != owner]
            messages.extend([{'role': 'assistant', 'content': own['text']},
                             {'role': 'user', 'content': json.dumps({
                                 'previous_round_peer_proposals': peers,
                                 'instruction': 'Use these proposals as advice, check against your own records, '
                                                'and return an updated JSON evidence response.'})}])
        prompt = backend.encode(messages)
        remaining = min(max_output, self.token_budget - self.tokens - len(prompt),
                        backend.max_model_len - len(prompt))
        if remaining <= 0:
            self.status = 'context_limit' if len(prompt) >= backend.max_model_len else 'token_budget'
            return None
        return {'prompt_token_ids': prompt, 'max_tokens': remaining,
                'seed': self.seed + 1009 * len(self.calls),
                'owner': owner, 'focus': focus, 'messages': messages,
                'response_schema': response_schema(self.task, owner)}

    def accept(self, request, output):
        owner = request['owner']
        atoms, parse_error = parse_atoms(output['text'])
        delivered = atoms
        if owner == self.fault_owner:
            if self.fault_behavior == 'silent':
                delivered = []
            elif self.fault_behavior == 'selective':
                hits_target = any(isinstance(a, dict) and a.get('slot') == self.suppressed_slot for a in atoms)
                delivered = [] if hits_target else atoms
            elif self.fault_behavior == 'invalid_reference':
                delivered = [{'slot': s, 'record_id': 'NONEXISTENT'} for s in self.task['schema']['slots']]
        ids = set(self.task['records']) if owner == 'central' else set(self.task['shards'][str(owner)])
        decisions = [self.verifier.submit(a, ids) for a in delivered]
        for result in decisions:
            if result['accepted']:
                self.votes[result['slot']].add(owner)
        self.tokens += output['input_tokens'] + output['output_tokens']
        self.calls.append({'call_index': len(self.calls), 'owner': owner, 'focus': request['focus'],
                           'output_allowance': request['max_tokens'],
                           'seed': request['seed'], 'input': request['messages'], **output,
                           'parse_error': parse_error, 'delivered': delivered, 'verification': decisions,
                           'tokens_cumulative': self.tokens, 'certificate_complete': self.completed()})
        if self.completed():
            self.status = 'completed'

    def result(self):
        cert = self.verifier.certificate() if self.completed() else None
        return {'episode_id': self.task['episode_id'], 'source_run_id': self.task['source_run_id'],
                'allocation_execution': ALLOCATION_EXECUTION if self.table is not None else 'method-native',
                'split': self.task['split'], 'family': self.task['family'], 'method': self.method,
                'seed': self.seed, 'fault_owner': self.fault_owner, 'fault_behavior': self.fault_behavior,
                'suppressed_slot': self.suppressed_slot, 'status': self.status,
                'token_budget': self.token_budget, 'call_budget': self.call_budget, 'tokens': self.tokens,
                'certificate': cert, 'certificate_replay': bool(cert and self.verifier.replay(cert)),
                'proposed_atoms': self.verifier.proposed, 'accepted_atoms': self.verifier.accepted,
                'rejected_atoms': self.verifier.rejected,
                'private_satisfiable': self.task['private']['satisfiable'], 'calls': self.calls}


def run_batched(episodes, backend, on_finish):
    active = list(episodes)
    while active:
        pending, requests = [], []
        for episode in active:
            request = episode.request(backend)
            if request is None:
                on_finish(episode.result())
            else:
                pending.append(episode)
                requests.append(request)
        if not pending:
            break
        outputs = backend.generate(requests)
        if len(outputs) != len(pending):
            raise RuntimeError('Backend output count does not match requests')
        for episode, request, output in zip(pending, requests, outputs):
            episode.accept(request, output)
        active = pending
