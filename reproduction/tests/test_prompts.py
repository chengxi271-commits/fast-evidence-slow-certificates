import unittest
from discovery.prompts import model_request, parse_atoms, response_schema


class PromptTests(unittest.TestCase):
    def test_private_catalog_is_not_serialized(self):
        task = {'schema': {'query_id': 'q'}, 'records': {'r1': {'event': 'x'}, 'r2': {'event': 'y'}},
                'shards': {'0': ['r1']}, 'private': {'catalog': 'SECRET_SENTINEL'},
                'provenance': {'r1': {'hidden': 'SECRET_SENTINEL'}}}
        body = model_request(task, 0)[1]['content']
        self.assertNotIn('SECRET_SENTINEL', body)
        self.assertIn('r1', body)
        self.assertNotIn('r2', body)

    def test_parse_outputs(self):
        self.assertEqual(parse_atoms('{"atoms":{}}'), ([], None))
        self.assertEqual(parse_atoms('```json\n{"atoms":{}}\n```'), ([], None))
        self.assertEqual(parse_atoms('{"atoms":{"p":"r1","q":null}}'),
                         ([{'slot':'p','record_id':'r1'}], None))
        self.assertEqual(parse_atoms('claim true')[1], 'invalid_json')
        self.assertEqual(parse_atoms('[]')[1], 'invalid_schema')

    def test_schema_uses_public_slots_and_visible_ids_only(self):
        task={'schema':{'slots':{'p':{},'q':{}}}, 'records':{'r1':{},'r2':{}},
              'shards':{'0':['r1']}, 'private':{'catalog':{'p':['r2']}}}
        schema=response_schema(task,0)
        self.assertEqual(schema['properties']['atoms']['required'],['p','q'])
        self.assertEqual(schema['properties']['atoms']['properties']['p']['anyOf'][0]['enum'],['r1'])
        task['shards']['0']=[]
        self.assertEqual(response_schema(task,0)['properties']['atoms']['properties']['p'],{'type':'null'})


if __name__ == '__main__':
    unittest.main()
