import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

from agents import SARSAAgent
from training import Session
from visualization import report


class ReportTests(unittest.TestCase):
    def test_short_runs_and_timeouts(self):
        run = Session(SARSAAgent(7), learn=True, limit=1)
        run.run(1)
        phases = dict(training=run, exploring=run, greedy=run)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "report.svg"
            report(path, {"Q-learning": phases, "SARSA": phases})
            root = ElementTree.parse(path)
            self.assertEqual(len(root.findall(".//{*}polyline")), 4)
            self.assertEqual(len(root.findall(".//{*}rect")), 97)
