import json
import unittest
from discovery.egrag import EGRAGEpisode
from discovery.runner import run_batched
from tests import test_runner
from tests.test_runner import StubBackend


class EGRAGTests(unittest.TestCase):
    def fixture(self, budget=24576):
        fixture = test_runner.RunnerTests()
        fixture.setUp()
        task = fixture.task
        advice = {(task['episode_id'], i): {'advice': {'key_passages': ['owner' + str(i)],
                   'clusters': {'support': [], 'contradiction': [], 'neutral': []}},
                   'preprocess_seconds': 1.0} for i in range(2)}
        return EGRAGEpisode(task, 'independent', 1, advice=advice, token_budget=budget)

    def test_owner_local_advice_and_common_readout(self):
        episode = self.fixture()
        request = episode.request(StubBackend())
        payload = json.loads(request['messages'][1]['content'])
        self.assertEqual(payload['evidence_graph_advice']['key_passages'], ['owner0'])
        self.assertNotIn('private', payload)
        rows = []
        run_batched([episode], StubBackend(), rows.append)
        self.assertEqual(rows[0]['method'], 'egrag_adapted')
        self.assertTrue(rows[0]['certificate_replay'])
        self.assertEqual(rows[0]['auxiliary_graph_seconds'], 1.0)

    def test_graph_prompt_is_charged_before_generation(self):
        class LengthBackend(StubBackend):
            max_model_len = 100000
            def encode(self, messages):
                return [1] * (50 if 'evidence_graph_advice' in messages[1]['content'] else 10)
        episode = self.fixture(budget=40)
        self.assertIsNone(episode.request(LengthBackend()))
        self.assertEqual(episode.status, 'token_budget')


if __name__ == '__main__':
    unittest.main()
