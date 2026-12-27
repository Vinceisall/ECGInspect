import unittest
import numpy as np
from calibration_audit import eligible, local_maps
from calibration_study import PUBLIC, RATE, ROOT, edb, sha
from guarded_counts import fit_exponent, guarded


class TemporalTests(unittest.TestCase):
    def test_gaps_overlap_entire_windows(self):
        samples = np.r_[np.arange(13, 40),np.arange(60,3600)]*RATE
        mask = eligible(samples).ravel()
        self.assertEqual(np.flatnonzero(~mask).tolist(),[0,1,3,4,5])
        self.assertTrue(eligible(np.arange(3600)*RATE).all())

    def test_guard_is_monotone_and_preserves_high_scores(self):
        x = np.geomspace(.00001, 1., 100)
        b = fit_exponent(x, x**1.5)
        self.assertAlmostEqual(b, 1.25)
        z = np.r_[x, 1.01, 3, 9]
        out = guarded(z, b)
        self.assertTrue((np.diff(out)>0).all())
        np.testing.assert_array_equal(out[z>=1],z[z>=1])
        self.assertAlmostEqual(fit_exponent(np.r_[x,4],np.r_[x**1.5,999]),b)

    def test_later_targets_do_not_change_local_maps(self):
        x = np.geomspace(.001, 10, 120).reshape(6,2,10)
        y = x.copy()
        args = [np.ones_like(x,dtype=bool),np.arange(6)%3]
        maps,_ = local_maps(x,y,*args)
        y[:,1] *= 100
        other,_ = local_maps(x,y,*args)
        for k in maps:
            np.testing.assert_array_equal(maps[k],other[k])

    def test_sensitivity_reconciles_with_original(self):
        folder = PUBLIC/"sensitivity"
        receipt = edb.read(folder/"audit.json")
        self.assertEqual(sha(ROOT/"calibration_audit.py"),receipt["script"])
        self.assertEqual(sha(PUBLIC/"prediction-lock.json"),receipt["lock"])
        for name,h in receipt["files"].items():
            self.assertEqual(sha(folder/name),h)
        summary = edb.read(folder/"summary.json")
        for k,name in enumerate(["first","next"]):
            a = summary["10"][str(k)]["raw"]
            self.assertEqual(a["actual"]+a["omitted"],edb.read(PUBLIC/(name+".json"))["raw"]["actual"])
        self.assertEqual(summary["5"]["0"],summary["10"]["0"])
        self.assertEqual(summary["30"]["0"],summary["10"]["0"])

    def test_temporal_freeze(self):
        folder = PUBLIC/"later"
        lock = edb.read(folder/"lock.json")
        self.assertIn(f"const exponent={lock['exponent']};",(ROOT/'web/studio.js').read_text(encoding='utf8'))
        self.assertEqual(len(lock["records"]),84)
        self.assertEqual(sorted(lock["records"]),sorted(lock["signals"]))
        for name,h in lock["sources"].items():
            self.assertEqual(sha(ROOT/name),h)
        for name,h in edb.read(folder/"receipt.json")["files"].items():
            self.assertEqual(sha(folder/name),h)
        for section in edb.read(folder/"results.json").values():
            self.assertEqual(section["raw"]["covered"],section["guarded"]["covered"])

