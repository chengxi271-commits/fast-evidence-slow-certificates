import unittest
from scripts.analyze_records import expected_units


class WorkloadCoverageTests(unittest.TestCase):
    def test_declared_seed_fault_and_method_grid(self):
        tasks = {name: {'episode_id': name, 'split': 'test', 'shards': {'0': [], '1': []},
                        'schema': {'slots': {'p': {}, 'q': {}}}} for name in ['run/a', 'run/b']}
        manifest = {'split': 'test', 'methods': 'central,independent', 'faults': 'none,silent',
                    'replicates': 3, 'seed': 123}
        units = expected_units(manifest, tasks)
        self.assertEqual(len(units), 18)
        self.assertIn(('run/b', 'independent', 110123, 'silent', 0, 'p'), units)
        self.assertFalse(any(u[1] == 'central' and u[3] == 'silent' for u in units))

    def test_secondary_baseline_has_identical_pairing_keys(self):
        tasks = {'run/a': {'episode_id': 'run/a', 'split': 'test',
                          'shards': {'0': [], '1': [], '2': []}, 'schema': {'slots': {'p': {}}}}}
        main = expected_units({'split': 'test', 'methods': 'independent', 'replicates': 3}, tasks)
        secondary = expected_units({'split': 'test', 'method': 'egrag_adapted', 'replicates': 3}, tasks)
        paired = lambda rows: {(u[0], *u[2:]) for u in rows}
        self.assertEqual(paired(main), paired(secondary))


if __name__ == '__main__':
    unittest.main()
