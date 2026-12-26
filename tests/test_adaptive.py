import csv
import json
import unittest
import numpy as np

from adaptive import AdaptiveQueue
from adaptive_study import paired, replay, ROOT, SETTING, sha
from adaptive_demo import render
from batch import select


class FeedbackTest(unittest.TestCase):
    def setUp(self):
        self.s = np.ones((4, 180))
        self.t = np.random.default_rng(29).random(self.s.shape)

    def test_one_observation_per_choice(self):
        q = AdaptiveQueue(self.s, self.t)
        with self.assertRaises(ValueError):
            q.observe(None, 0)
        a = q.propose()
        self.assertIs(a, q.propose())
        for value in (-1, True, 2.5):
            with self.assertRaises(ValueError):
                q.observe(a, value)
        q.observe(a, 2)
        with self.assertRaises(ValueError):
            q.observe(a, 2)

    def test_calibration(self):
        q = AdaptiveQueue(self.s, self.t)
        for _ in range(36):
            c = q.propose()
            q.observe(c, 2 if c.record == 1 else 0)
        self.assertEqual(q.n, [9]*4)
        c = q.propose()
        self.assertEqual(c.record, 1)
        self.assertAlmostEqual(c.priority, 20/11)

    def test_only_selected_cells_revealed(self):
        seen = set()
        def observer(i,j):
            self.assertNotIn((i,j), seen)
            seen.add((i,j))
            return 5 if i == 3 else 0
        m = replay(self.s, self.t, "posterior", 36, observer)
        self.assertEqual(set(zip(*np.where(m))), seen)
        self.assertEqual(len(seen), 72)
        self.assertEqual(m[3].sum(), 36)

    def test_exact_static_and_fixed(self):
        for mode, old in [("fixed","fixed"), ("static","bounded")]:
            m = replay(self.s, self.t, mode, 36, lambda i,j: 99)
            np.testing.assert_array_equal(m, select(self.s, self.t, old))

    def test_receipts_and_bootstrap(self):
        folder = ROOT / "adaptive"
        lock = json.loads((folder / "predictions.json").read_text())
        for f,h in lock["sources"].items():
            self.assertEqual(sha(ROOT / f), h)
        stamp = json.loads((folder / "evaluation-lock.json").read_text())
        self.assertEqual(stamp["predictions"], sha(folder / "predictions.json"))
        self.assertEqual(stamp["analysis"], sha(ROOT / "adaptive_study.py"))
        for name, (n,seed) in SETTING.items():
            p = folder / name
            receipt = json.loads((p / "receipt.json").read_text())
            for f, h in receipt["results"].items():
                self.assertEqual(sha(p / f), h)
            with (p / "batches.csv").open() as f:
                rows = [{k:int(v) for k,v in r.items() if k != "records"} for r in csv.DictReader(f)]
            self.assertEqual(len(rows), n)
            self.assertEqual(paired(rows, seed), json.loads((p / "primary.json").read_text()))

    def test_standalone_no_waveform(self):
        html = render()
        self.assertNotIn("__DATA__", html)
        self.assertNotIn("__APP__", html)
        self.assertNotIn("p_signal", html)
        self.assertNotIn("fetch(", html)
