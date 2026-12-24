import unittest
from discovery.analysis import completion_at_tokens, restricted_cost, paired_cluster_difference


def row(run, method, complete, cost=100):
    return {'source_run_id': run, 'episode_id': run + '/q', 'seed': 1,
            'fault_owner': None, 'suppressed_slot': 'a', 'method': method,
            'fault_behavior': 'none', 'private_satisfiable': True, 'status': 'completed' if complete else 'call_budget',
            'calls': [{'certificate_complete': complete, 'tokens_cumulative': cost}]}


class AnalysisTests(unittest.TestCase):
    def test_budget_and_censoring(self):
        r = row('r', 'm', True, 100)
        self.assertEqual(completion_at_tokens(r, 99), 0)
        self.assertEqual(completion_at_tokens(r, 100), 1)
        self.assertEqual(restricted_cost(row('r', 'm', False), 1000), 1000)

    def test_cluster_pairing(self):
        rows = [row('r1', 'a', True), row('r1', 'b', False), row('r2', 'a', True), row('r2', 'b', True)]
        result = paired_cluster_difference(rows, 'a', 'b', 'none', 1000, draws=100)
        self.assertEqual(result['clusters'], 2)
        self.assertEqual(result['difference'], .5)

    def test_unpaired_result_rejected(self):
        with self.assertRaises(ValueError):
            paired_cluster_difference([row('r1', 'a', True)], 'a', 'b', 'none', 1000)

    def test_duplicate_result_rejected(self):
        with self.assertRaises(ValueError):
            paired_cluster_difference([row('r1', 'a', True)] * 2, 'a', 'b', 'none', 1000)


if __name__ == '__main__':
    unittest.main()
