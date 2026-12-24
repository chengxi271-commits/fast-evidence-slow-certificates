import unittest
from discovery.verify import CertificateVerifier, private_catalog


class VerificationTests(unittest.TestCase):
    def setUp(self):
        self.schema = {'query_id': 'q', 'rule_version': 'record-v1',
                       'scope': [{'field': 'host', 'value': 'h'}],
                       'slots': {'p': {'conditions': [{'field': 'event.kind', 'value': 'process'}]},
                                 'r': {'conditions': [{'field': 'message', 'op': 'contains', 'value': 'registry'}]}},
                       'any_of': [['p', 'r']]}
        self.records = {'1': {'host': 'h', 'event': {'kind': 'process'}},
                        '2': {'host': 'h', 'message': 'REGISTRY modification'},
                        '3': {'host': 'other', 'message': 'registry'}}
        self.v = CertificateVerifier(self.schema, self.records)

    def test_valid_joint_certificate_and_replay(self):
        self.v.submit({'slot': 'p', 'record_id': '1'}, {'1'})
        self.assertFalse(self.v.complete())
        self.v.submit({'slot': 'r', 'record_id': '2'}, {'2'})
        self.assertTrue(self.v.complete())
        self.assertTrue(self.v.replay(self.v.certificate()))

    def test_model_truth_flag_is_ignored(self):
        self.assertFalse(self.v.submit({'slot': 'p', 'record_id': '2', 'valid': True}, {'2'})['accepted'])

    def test_scope_and_access_are_enforced(self):
        self.assertFalse(self.v.submit({'slot': 'r', 'record_id': '3'}, {'3'})['accepted'])
        self.assertFalse(self.v.submit({'slot': 'p', 'record_id': '1'}, set())['accepted'])

    def test_duplicate_and_conflicting_id_do_not_create_evidence(self):
        a = {'slot': 'p', 'record_id': '1'}
        self.assertTrue(self.v.submit(a, {'1'})['new_record'])
        self.assertFalse(self.v.submit(a, {'1'})['new_record'])
        self.assertFalse(self.v.submit({'slot': 'r', 'record_id': '1'}, {'1'})['accepted'])
        self.assertFalse(self.v.complete())

    def test_replay_binds_query_and_rule_version(self):
        cert = {'query_id': 'q', 'rule_version': 'wrong',
                'premises': [{'slot': 'p', 'record_id': '1'}, {'slot': 'r', 'record_id': '2'}]}
        self.assertFalse(self.v.replay(cert))

    def test_private_catalog_uses_raw_records(self):
        self.assertEqual(private_catalog(self.schema, self.records), {'p': ['1'], 'r': ['2']})

    def test_malformed_output_is_rejected(self):
        for atom in (None, [], {'slot': []}, {'slot': 'p', 'record_id': []}):
            self.assertFalse(self.v.submit(atom, set(self.records))['accepted'])


if __name__ == '__main__':
    unittest.main()
