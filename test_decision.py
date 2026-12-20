import unittest
from main import decide_type


class DecisionTests(unittest.TestCase):
    def test_review(self):
        self.assertEqual(decide_type([('DEMO123', .9, 'car')] * 3,
                                     {'DEMO123': {'type': 'truck'}}), 'review')

    def test_match(self):
        self.assertEqual(decide_type([('DEMO123', .9, 'truck')] * 3,
                                     {'DEMO123': {'type': 'truck'}}), 'match')

    def test_uncertain(self):
        self.assertEqual(decide_type([('DEMO123', .4, 'car')], {}), 'uncertain')


if __name__ == '__main__':
    unittest.main()
