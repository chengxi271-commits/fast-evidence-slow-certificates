import json
from pathlib import Path
import unittest
from scripts.prepare_cross_owner import repartition


class CrossOwnerTests(unittest.TestCase):
    def test_every_retained_record_has_two_owners_and_truth_is_unchanged(self):
        path=Path(__file__).resolve().parents[1]/'results/tasks.jsonl'
        if not path.exists(): self.skipTest('Original source task fixture is not present')
        for line in path.read_text(encoding='utf-8').splitlines():
            old=json.loads(line)
            if old['family']!='conjunction':continue
            new,requirements=repartition(old)
            self.assertEqual(old['records'],new['records'])
            self.assertEqual(old['schema']['slots'],new['schema']['slots'])
            self.assertEqual(old['schema']['any_of'],new['schema']['any_of'])
            self.assertEqual(old['source_run_id'],new['source_run_id'])
            self.assertEqual(old['split'],new['split'])
            for rid in new['records']:
                self.assertEqual(sum(rid in ids for ids in new['shards'].values()),2)
            self.assertEqual(set(requirements.values()),{2 if old['private']['satisfiable'] else None})

if __name__=='__main__':unittest.main()
