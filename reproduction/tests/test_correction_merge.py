import json
from pathlib import Path
import tempfile
import unittest

from discovery.runner import ALLOCATION_EXECUTION
from scripts.analyze_records import expected_units
from scripts.merge_corrected_records import merge


class CorrectionMergeTests(unittest.TestCase):
    def fixture(self, root, model='Qwen/Qwen3-4B'):
        tasks={'r/q':{'episode_id':'r/q','split':'test','shards':{'0':[],'1':[],'2':[]},
                      'schema':{'slots':{'p':{}}}}}
        manifest={'model':model,'revision':'fixed','split':'test','seed':123,'replicates':1,
                  'methods':'progress,static_fitted,marginal_greedy,residual_cut,independent',
                  'faults':'none,silent,selective,invalid_reference','calibration_values':{}}
        def write(folder, m, corrected):
            folder.mkdir()
            (folder/'manifest.json').write_text(json.dumps(m))
            rows=[]
            for key in sorted(expected_units(m,tasks),key=str):
                row=dict(zip(('episode_id','method','seed','fault_behavior','fault_owner','suppressed_slot'),key))
                row.update(certificate_replay=False,status='call_budget',tokens=100)
                if corrected: row['allocation_execution']=ALLOCATION_EXECUTION
                rows.append(row)
            (folder/'episodes.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            return folder/'episodes.jsonl'
        original=write(root/'original',manifest,False)
        corrected=dict(manifest,methods='progress,static_fitted,marginal_greedy,residual_cut',
                       faults='silent,selective,invalid_reference',allocation_execution=ALLOCATION_EXECUTION)
        replacement=write(root/'corrected',corrected,True)
        return tasks,original,replacement

    def test_4b_exact_replacement_grid_and_provenance(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);tasks,original,replacement=self.fixture(root)
            report=merge(original,[replacement],tasks,root/'merged')
            self.assertEqual(report['counts'],{'corrected':12,'reused':8})
            rows=[json.loads(l) for l in (root/'merged/episodes.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows),20)
            self.assertEqual(sum(r.get('allocation_execution')==ALLOCATION_EXECUTION for r in rows),12)
            self.assertTrue(all('execution_provenance' in r for r in rows))

    def test_8b_requires_nofault_blocks(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);tasks,original,replacement=self.fixture(root,'Qwen/Qwen3-8B')
            with self.assertRaisesRegex(ValueError,'predeclared'):
                merge(original,[replacement],tasks,root/'merged')

    def test_reject_old_execution_and_changed_calibration(self):
        for bad_key,bad_value in [('allocation_execution','old'),('calibration_values',{'changed':True})]:
            with self.subTest(key=bad_key),tempfile.TemporaryDirectory() as d:
                root=Path(d);tasks,original,replacement=self.fixture(root)
                p=replacement.parent/'manifest.json';m=json.loads(p.read_text());m[bad_key]=bad_value;p.write_text(json.dumps(m))
                with self.assertRaises(ValueError):merge(original,[replacement],tasks,root/'merged')


if __name__=='__main__':unittest.main()
