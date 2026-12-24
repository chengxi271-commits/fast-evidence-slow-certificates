import json
import unittest
from discovery.runner import Episode, run_batched, allocation_to_call_probabilities, estimated_problem
from discovery.model import Action, Problem
from discovery.allocation import robust_progress
from unittest.mock import Mock


class StubBackend:
    max_model_len = 1000

    def encode(self, messages):
        return [1] * 10

    def generate(self, requests):
        outputs = []
        for r in requests:
            payload = json.loads(r['messages'][1]['content'])
            matches = [x['record_id'] for x in payload['records'] if x['x'] == 1]
            atoms = {'p': matches[0] if matches else None}
            outputs.append({'text': json.dumps({'atoms': atoms}), 'input_tokens': 10,
                            'output_tokens': 5, 'finish_reason': 'stop', 'batch_wall_seconds': 0, 'batch_size': len(requests)})
        return outputs


class RunnerTests(unittest.TestCase):
    def test_resource_shares_convert_to_call_probabilities(self):
        problem = Problem(('p',), (1,), 2, 1,
                          (Action('cheap', 0, 1, ((1, 1),)),
                           Action('expensive', 1, .5, ((1, 1),))))
        allocation = robust_progress(problem, 1)
        self.assertAlmostEqual(allocation.weights[0], 1/3)
        q = allocation_to_call_probabilities(problem, allocation.weights)
        self.assertAlmostEqual(q[0], .5)
        self.assertAlmostEqual(q[1], .5)
        realized_resource = (q[0] / (q[0] + 2*q[1]), 2*q[1] / (q[0] + 2*q[1]))
        for expected, realized in zip(allocation.weights, realized_resource):
            self.assertAlmostEqual(expected, realized)
        self.assertAlmostEqual(min(q) / (q[0] + 2*q[1]), allocation.value)

    def test_equal_cost_and_pure_allocations_are_preserved(self):
        equal = Problem(('p',), (1,), 2, 1,
                        (Action('a', 0, 2, ((1, 1),)), Action('b', 1, 2, ((1, 1),))))
        self.assertEqual(allocation_to_call_probabilities(equal, (.25, .75)), (.25, .75))
        unequal = Problem(('p',), (1,), 2, 0,
                          (Action('a', 0, 1, ((1, 1),)), Action('b', 1, .5, ((1, 1),))))
        self.assertEqual(allocation_to_call_probabilities(unequal, (0, 1)), (0, 1))

    def test_all_fitted_methods_sample_call_probabilities(self):
        calibration = {f'or:{owner}:{focus}': {'samples': 1, 'marks': {'1': 1},
                                               'mean_tokens': 1000*(owner+1)}
                       for owner in (0, 1) for focus in ('all', 'p')}
        for method in ('progress', 'static_fitted', 'marginal_greedy', 'residual_cut'):
            with self.subTest(method=method):
                episode = Episode(self.task, method, 1, fault_owner=0, fault_behavior='silent',
                                  calibration=calibration)
                episode.rng = Mock()
                episode.rng.choices.return_value = [0]
                episode.choose_action()
                sampled = episode.rng.choices.call_args.kwargs['weights']
                expected = allocation_to_call_probabilities(episode.problem, episode.table[0])
                self.assertEqual(sampled, expected)
                owner_probs = [sum(q for q,a in zip(sampled, episode.problem.actions) if a.owner==i)
                               for i in (0,1)]
                self.assertAlmostEqual(owner_probs[0], .5)
                self.assertAlmostEqual(owner_probs[1], .5)

    def setUp(self):
        self.task = {'episode_id': 'run/q', 'source_run_id': 'run', 'split': 'development', 'family': 'or',
                     'schema': {'query_id': 'q', 'rule_version': 'v1', 'slots': {'p': {'conditions': [{'field': 'x', 'value': 1}]}}, 'any_of': [['p']]},
                     'records': {'r0': {'x': 1}, 'r1': {'x': 1}}, 'shards': {'0': ['r0'], '1': ['r1']},
                     'private': {'satisfiable': True}}

    def test_live_budget_and_certificate(self):
        output = []
        run_batched([Episode(self.task, 'independent', 1)], StubBackend(), output.append)
        self.assertEqual(output[0]['status'], 'completed')
        self.assertTrue(output[0]['certificate_replay'])
        self.assertEqual(output[0]['tokens'], 15)

    def test_silent_owner_cost_is_counted(self):
        output = []
        run_batched([Episode(self.task, 'independent', 1, 0, 'silent')], StubBackend(), output.append)
        self.assertEqual(output[0]['tokens'], 30)
        self.assertTrue(output[0]['certificate_replay'])

    def test_token_cap_censors_without_extra_call(self):
        output = []
        run_batched([Episode(self.task, 'independent', 1, 0, 'silent', token_budget=20)], StubBackend(), output.append)
        self.assertEqual(output[0]['status'], 'token_budget')
        self.assertEqual(output[0]['tokens'], 15)

    def test_vote_requires_distinct_owners(self):
        output = []
        run_batched([Episode(self.task, 'vote', 1)], StubBackend(), output.append)
        self.assertEqual(len(output[0]['calls']), 2)
        self.assertTrue(output[0]['certificate_replay'])

    def test_debate_is_previous_round_synchronous(self):
        episode = Episode(self.task, 'debate', 1)
        episode.calls = [{'owner': 0, 'text': 'owner0_round0', 'delivered': ['old0']},
                         {'owner': 1, 'text': 'owner1_round0', 'delivered': ['old1']}]
        request = episode.request(StubBackend())
        self.assertEqual(request['messages'][-2]['content'], 'owner0_round0')
        peers = json.loads(request['messages'][-1]['content'])['previous_round_peer_proposals']
        self.assertEqual(peers, [{'owner': 1, 'proposals': ['old1']}])
        episode.calls.append({'owner': 0, 'text': 'owner0_round1', 'delivered': ['new0']})
        request = episode.request(StubBackend())
        peers = json.loads(request['messages'][-1]['content'])['previous_round_peer_proposals']
        self.assertEqual(peers, [{'owner': 0, 'proposals': ['old0']}])

    def test_selective_withholding_suppresses_the_whole_mark(self):
        self.task['schema']['slots']['q'] = {'conditions': [{'field': 'x', 'value': 1}]}
        self.task['schema']['any_of'] = [['p', 'q']]
        episode = Episode(self.task, 'independent', 1, 0, 'selective', 'p')
        request = episode.request(StubBackend())
        episode.accept(request, {'text': json.dumps({'atoms': {'p':'r0','q':'r0'}}),
            'input_tokens': 10, 'output_tokens': 15, 'finish_reason': 'stop',
            'batch_wall_seconds': 0, 'batch_size': 1})
        self.assertEqual(episode.calls[0]['delivered'], [])
        self.assertEqual(episode.verifier.evidence, {})


if __name__ == '__main__':
    unittest.main()
