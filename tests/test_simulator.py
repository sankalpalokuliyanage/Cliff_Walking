import tkinter as tk
import unittest
from copy import deepcopy

from simulator import Lab


class LabTests(unittest.TestCase):
    def test_controls_and_paired_playback(self):
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            if "display" in str(exc):
                self.skipTest(str(exc))
            raise
        self.addCleanup(root.destroy)
        root.withdraw()
        lab = Lab(root)
        lab.toggle()
        self.assertIsNotNone(lab.timer)
        lab.batch()
        self.assertIsNone(lab.timer)
        self.assertEqual(lab.mode.get(), "Greedy test")
        old = deepcopy([s.agent.q for s in lab.training])
        for _ in range(17):
            lab.single()
        self.assertEqual([s.score for s in lab.sessions], [-13, -17])
        self.assertTrue(all(s.outcome == "goal" for s in lab.sessions))
        lab.mode.set("Exploring test")
        lab.switch()
        lab.single()
        self.assertEqual(lab.sessions[0].epsilon, 0.1)
        self.assertEqual(old, [s.agent.q for s in lab.training])
        lab.reset()
        self.assertFalse(lab.training[0].history)
