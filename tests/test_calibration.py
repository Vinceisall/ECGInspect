import csv
import unittest
import numpy as np

from calibration_study import PUBLIC, crossfit, edb, sources, sha
from count_calibration import adjust, deviance, fit_counts, update_multiplier, preview
from study import inclusion


class CalibrationTests(unittest.TestCase):
    def test_known_power(self):
        x = np.geomspace(.001, 8, 100)
        y = .7*x**1.4
        self.assertAlmostEqual(fit_counts(x, y)["exponent"], 1.4)
        for power in (False, True):
            p = fit_counts(x, y, power)
            self.assertAlmostEqual(adjust(x, p).sum(), y.sum())
        self.assertEqual(fit_counts(x, y, False)["exponent"], 1)

    def test_ties_and_total(self):
        x = np.repeat([.1, .4, 1.2, 7.1], 10)
        result = preview(np.broadcast_to(x[:, None, None]/20, (40, 2, 10)))
        self.assertAlmostEqual(result["raw"], x.sum())
        self.assertAlmostEqual(result["estimate"], sum(result["windows"]))
        for k in range(len(x)+1):
            np.testing.assert_array_equal(inclusion(x, k), inclusion(result["windows"], k))

    def test_hold_out_all_records_for_same_person(self):
        x = np.array([[1.,2.],[3.,2.],[2.,5.],[1.,4.]])
        y = x.copy()
        groups = [1,1,2,3]
        a, _ = crossfit(x, y, groups)
        y[1] *= 500
        b, _ = crossfit(x, y, groups)
        for key in a:
            np.testing.assert_array_equal(a[key][:2], b[key][:2])
            self.assertFalse(np.array_equal(a[key][2:], b[key][2:]))

    def test_deviance_and_limits(self):
        np.testing.assert_allclose(deviance([2,3],[0,3]), [4,0])
        self.assertEqual(fit_counts([1,2],[3,0])["exponent"], .1)
        self.assertEqual(fit_counts([1,2],[0,3])["exponent"], 3.)
        for x,y in (([0], [1]), ([1], [0]), ([2],[1,1]), ([1],[np.nan]), ([1],[-1])):
            with self.assertRaises(ValueError):
                fit_counts(x, y)

    def test_feedback_ignores_unseen_labels_and_breaks_ties_by_time(self):
        x = [1.,3.,2.,2.]
        self.assertAlmostEqual(update_multiplier(x,[np.nan,1,3,np.nan],2), 14/15)
        self.assertAlmostEqual(update_multiplier(x,[3,1,3,500],2), 14/15)
        self.assertAlmostEqual(update_multiplier(x,[0,0,0,0]), 10/18)

    def test_published_study(self):
        lock = edb.read(PUBLIC/"prediction-lock.json")
        self.assertEqual(lock["sources"], sources())
        self.assertEqual(lock["profile"], sha(PUBLIC/"edb.json"))
        self.assertEqual(len(lock["records"]), 84)
        self.assertEqual(sorted(lock["records"]), sorted(lock["signals"]))
        receipt = edb.read(PUBLIC/"receipt.json")
        self.assertEqual(receipt["lock"], sha(PUBLIC/"prediction-lock.json"))
        for name, digest in receipt["results"].items():
            self.assertEqual(sha(PUBLIC/name), digest)
        for name, count in (("internal",90),("first",84),("next",84)):
            summary = edb.read(PUBLIC/(name+".json"))
            with (PUBLIC/(name+"-records.csv")).open() as f:
                rows = list(csv.DictReader(f))
            for method in {r["method"] for r in rows}:
                part = [r for r in rows if r["method"] == method]
                self.assertEqual(len({r["record"] for r in part}), count)
                self.assertAlmostEqual(sum(float(r["predicted"]) for r in part), summary[method]["total"])
                self.assertAlmostEqual(sum(float(r["gain"]) for r in part)/count, summary[method]["gain"])
                self.assertEqual(summary[method]["covered"], summary["raw"]["covered"])

