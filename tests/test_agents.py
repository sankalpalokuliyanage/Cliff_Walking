import unittest

from agents import RandomAgent


class RandomTests(unittest.TestCase):
    def test_all_directions_and_seed(self):
        first, second = RandomAgent(42), RandomAgent(42)
        actions = [first.select_action(36) for _ in range(100)]
        self.assertEqual(set(actions), set(range(4)))
        self.assertEqual(actions, [second.select_action(0) for _ in actions])
