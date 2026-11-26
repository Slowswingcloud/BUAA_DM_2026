"""Request protocol checks, with no paid API calls."""
import unittest
from thinking_numeric_protocol import make_plan,ThinkingNumericBuilder


class ThinkingProtocolTests(unittest.TestCase):
    def test_coverage_padding_and_order(self):
        plan=make_plan('deepseek-v4-pro')
        self.assertEqual(len(plan['tasks']),25)
        for role,expected in [('development',100),('development_permuted',100),('calibration',282),('holdout',1933)]:
            tasks=[t for t in plan['tasks'] if t['role']==role]
            ids=[i for t in tasks for i in t['sample_ids'][:t['valid_n']]]
            self.assertEqual(len(ids),expected)
            self.assertEqual(len(set(ids)),expected)
            self.assertTrue(all(len(t['sample_ids'])==100 for t in tasks))
        self.assertEqual(set(plan['tasks'][0]['sample_ids']),set(plan['tasks'][1]['sample_ids']))
        self.assertNotEqual(plan['tasks'][0]['sample_ids'],plan['tasks'][1]['sample_ids'])

    def test_actual_request_mode_and_privacy(self):
        plan=make_plan('deepseek-v4-pro');builder=ThinkingNumericBuilder(plan)
        body,reserve=builder.build(plan['tasks'][0])
        self.assertEqual(body['thinking'],{'type':'enabled'})
        self.assertEqual(body['reasoning_effort'],'low')
        self.assertEqual(body['max_tokens'],2048)
        self.assertNotIn('temperature',body)
        self.assertLess(reserve,.018)
        prompt=body['messages'][1]['content']
        for identifier in plan['tasks'][0]['sample_ids']:
            self.assertNotIn(identifier,prompt)
        self.assertIsNone(builder.test)


if __name__=='__main__':unittest.main()
