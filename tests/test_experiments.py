import unittest

from agents import QLearningAgent
from experiments import trial


class ExperimentTests(unittest.TestCase):
    def test_no_exploration_is_greedy(self):
        rows = dict(trial(QLearningAgent, 42, 0))
        self.assertEqual(rows["greedy"], rows["exploring"])
        self.assertEqual(rows["greedy"], (-13, 0, 13, 1))
