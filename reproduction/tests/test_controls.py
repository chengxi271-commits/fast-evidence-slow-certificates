import unittest
from discovery.controls import minimum_honest_owners,deterministic_cycle,compare_frozen

class ControlTests(unittest.TestCase):
    def setUp(self):
        self.task={'schema':{'query_id':'q','rule_version':'v1','slots':{
            'p':{'conditions':[{'field':'x','value':1}]},'q':{'conditions':[{'field':'x','value':2}]}},
            'any_of':[['p','q']]},'records':{'a':{'x':1},'b':{'x':2}},'shards':{'0':['a'],'1':['b']},
            'private':{'catalog':'NOT_AN_INPUT_TO_THE_SOLVER'}}

    def test_joint_requirement_is_computed_from_visible_records(self):
        self.assertEqual(minimum_honest_owners(self.task),2)
        self.assertIsNone(minimum_honest_owners(self.task,0))
        self.assertTrue(deterministic_cycle(self.task)['certificate_replay'])
        self.assertFalse(deterministic_cycle(self.task,0)['completed'])

    def test_frozen_equality_uses_the_actual_verifier(self):
        row={'calls':[{'owner':0,'delivered':[{'slot':'p','record_id':'a'},{'slot':'q','record_id':'a'}]},
                      {'owner':1,'delivered':[{'slot':'q','record_id':'b'},{'slot':'q','record_id':'b'}]}]}
        out=compare_frozen(self.task,row)
        self.assertEqual(out,{'transitions':2,'records':2,'complete':True})
