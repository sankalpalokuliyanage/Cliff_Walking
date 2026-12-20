import unittest
from copy import deepcopy

from agents import QLearningAgent, SARSAAgent, RandomAgent
from training import Session, evaluate


class TrainingTests(unittest.TestCase):
    def test_sarsa_reuses_action_after_a_fall(self):
        a = SARSAAgent(7, alpha=1)
        a.q[36] = [-2, -2, -2, -1]
        run = Session(a, learn=True)
        self.assertEqual(run.advance(), (36, 3, -100, 36))
        self.assertEqual(a.q[36][3], -101)
        self.assertFalse(run.history)
        self.assertEqual(run.advance()[1], 3)
        self.assertEqual(run.env.falls, 2)

    def test_cutoff_still_bootstraps(self):
        a = QLearningAgent(1, alpha=1)
        a.q[36][0] = 1
        a.q[24][0] = 3
        row = Session(a, learn=True, limit=1).run(1)[0]
        self.assertEqual((row.outcome, a.q[36][0]), ("timeout", 2))

    def test_frozen_and_reproducible(self):
        for cls in (QLearningAgent, SARSAAgent):
            a = cls(42)
            run = Session(a, learn=True, epsilon=0.1)
            run.run(500)
            before = deepcopy(a.q), a.rng.getstate()
            result = evaluate(a, 5)
            self.assertEqual(before, (a.q, a.rng.getstate()))
            self.assertEqual(result.history, evaluate(a, 5).history)
            self.assertTrue(all(x.reward == -x.steps - 99*x.falls for x in run.history))

    def test_limits(self):
        with self.assertRaises(ValueError):
            Session(RandomAgent(), limit=0)
        with self.assertRaises(TypeError):
            Session(RandomAgent(), learn=True)
