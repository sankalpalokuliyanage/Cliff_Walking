import unittest

from agents import QLearningAgent, SARSAAgent


class LearningTests(unittest.TestCase):
    def test_max_and_terminal(self):
        a = QLearningAgent(alpha=0.5, gamma=0.9)
        a.q[25] = [-4, -100, -9, -2]
        a.update(24, 3, -1, 25, False, 1)
        self.assertAlmostEqual(a.q[24][3], -1.4)
        a.q[47] = [99]*4
        a.update(35, 1, -1, 47, True)
        self.assertEqual(a.q[35][1], -0.5)

    def test_policy(self):
        a = QLearningAgent(7)
        self.assertEqual(len(a.q), 48)
        a.q[0][2] = 1
        self.assertEqual(a.select_action(0, 0), 2)
        self.assertEqual({a.select_action(0, 1) for _ in range(80)}, set(range(4)))
        with self.assertRaises(ValueError):
            a.select_action(0, 2)
        with self.assertRaises(ValueError):
            QLearningAgent(alpha=0)

    def test_sarsa_uses_the_risky_action(self):
        a = SARSAAgent(alpha=0.5, gamma=0.9)
        a.q[25] = [-4, -100, -9, -2]
        a.update(24, 3, -1, 25, False, 1)
        self.assertAlmostEqual(a.q[24][3], -45.5)
        a.update(35, 1, -1, 47, True)
        self.assertEqual(a.q[35][1], -0.5)
        with self.assertRaises(ValueError):
            a.update(24, 3, -1, 25, False)
