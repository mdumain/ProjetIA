import unittest
from copy import deepcopy
from src.evaluate_agent import (configuration, score_calls, same_args, rate, read_json, CASES)


class TestEvaluation(unittest.TestCase):
    def test_questions(self):
        cases = read_json(CASES)
        self.assertEqual(len(cases), 30)
        self.assertEqual(len({c['id'] for c in cases}), 30)

    def test_configuration_b(self):
        tools = [{'function': {'name':'get_weather'}},
                 {'function': {'name':'get_recommendation', 'parameters': {'properties': {
                     'duration_minutes': {}, 'energy_kwh': {}, 'city': {}, 'drying_hours': {}}}}}]
        before = deepcopy(tools)
        b = configuration('B', tools)
        self.assertEqual(len(b), 1)
        self.assertNotIn('city', b[0]['function']['parameters']['properties'])
        self.assertEqual(tools, before)
        self.assertEqual(configuration('A', tools), [])

    def test_arguments(self):
        self.assertTrue(same_args({'city':'Belfort','hours':3}, {'city':'belfort','hours':3}))
        self.assertFalse(same_args({'hours':1}, {'hours':True}))
        self.assertFalse(same_args({'hours':3}, {'hours':3.0}))
        self.assertFalse(same_args({'hours':3}, {'hours':4}))

    def test_scoring(self):
        case = {'outil':'get_carbon_forecast', 'arguments':{'hours':3}}
        call = {'outil':'get_carbon_forecast', 'arguments':{'hours':3}}
        self.assertEqual(score_calls(case, 'A', []), ('',''))
        self.assertEqual(score_calls(case, 'C', [call]), (1,1))
        self.assertEqual(score_calls(case, 'C', []), (0,0))
        self.assertEqual(score_calls(case, 'C', [call,call]), (0,0))
        self.assertEqual(score_calls({'outil':None,'arguments':{}}, 'C', []), (1,''))

    def test_rate(self):
        self.assertEqual(rate([{'x':'1'},{'x':'0'},{'x':''}], 'x'), (50.0,2))
        self.assertEqual(rate([{'x':''}], 'x'), ('',0))


if __name__ == '__main__':
    unittest.main()
