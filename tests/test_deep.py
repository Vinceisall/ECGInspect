import csv
import json
import unittest
import numpy as np
from deep_model import decompose, PUB, MODELS, SEEDS
from deep_study import count_losses, summarize, paired
from deep_predict import sources, sha, ROOT, N, STEP, FS
from deep_audit import gaps, summarize as audit_summary
from deep_demo import build


def read(name):
    return json.loads((PUB/name).read_bytes())


def rows(name):
    with (PUB/name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


class DeepTests(unittest.TestCase):
    def test_factorial_variance(self):
        out = decompose(np.array([[1,3],[7,5]])[:,:,None])
        for key, val in dict(center=4, deep=2, head=0, interaction=1, previous=1,
                             joint=np.sqrt(5)).items():
            np.testing.assert_allclose(out[key], [val])
        self.assertEqual(out["members"].tolist(),[[2],[6]])

    def test_decomposition_permutation(self):
        grid = np.random.default_rng(1).random((5,128,180))
        a = decompose(grid)
        b = decompose(grid[::-1,::-1,:])
        for k in ("joint","center","deep","head","interaction"):
            np.testing.assert_allclose(a[k],b[k])
        np.testing.assert_allclose(a["joint"]**2,a["deep"]**2+a["head"]**2+a["interaction"]**2)
        for invalid in (grid[:1], grid[:,:1], -grid, grid*np.nan):
            with self.assertRaises(ValueError):
                decompose(invalid)

    def test_poisson_mixture(self):
        y = np.array([0,1,3])
        scores = count_losses(np.ones((5,3)), y)
        for v in scores.values():
            np.testing.assert_allclose(v,[1,1,1+np.log(6)])
        m = count_losses(np.array([[1.],[3.]]),np.zeros(1))
        self.assertAlmostEqual(m["mixture"][0],-np.log((np.exp(-1)+np.exp(-3))/2))
        self.assertEqual(m["average"][0],2)
        with self.assertRaises(ValueError):
            count_losses(np.zeros((2,3)), y)

    def test_gaps_on_boundary(self):
        q = gaps(np.array([-FS, 0, STEP, STEP+FS, STEP*2+FS]))
        self.assertEqual(q.shape,(N,))
        self.assertEqual(q[:4].tolist(),[10.,10.,10.,0.])
        self.assertEqual(gaps(np.array([STEP-4*FS,STEP]))[1],0.)

    def test_grouping(self):
        a = paired(["a","a","b"],[1,-2,5],[1,2,10])
        b = paired(["a","b"],[-1,5],[3,10])
        self.assertEqual(a,b)
        self.assertEqual(a["negative"],1)
        self.assertAlmostEqual(a["delta"],4/13)

    def test_weights_and_histories(self):
        self.assertEqual(len(set(sha(p) for p in MODELS)),5)
        for seed,path in zip(SEEDS[1:],MODELS[1:],strict=True):
            cfg = read(f"net{seed}-history.json")
            self.assertEqual(cfg["sha256"],sha(path))
            self.assertEqual(cfg["seed"],seed)
            self.assertEqual(len(cfg["history"]),10)
            self.assertEqual(max(cfg["history"],key=lambda r:r["mean"])["epoch"],cfg["epoch"])
            self.assertEqual(read(path.name)["epoch"],cfg["epoch"])

    def test_published_receipts(self):
        stamp, receipt = read("prediction-lock.json"),read("receipt.json")
        self.assertEqual(stamp["sources"],sources())
        self.assertEqual(len(stamp["records"]),153)
        self.assertEqual(receipt["lock"],sha(PUB/"prediction-lock.json"))
        self.assertEqual(receipt["scorer"],sha(ROOT/"deep_study.py"))
        for k,h in receipt["results"].items():
            self.assertEqual(h,sha(PUB/k))
        audit = read("sensitivity.json")
        for k,p in (("table",PUB/"sensitivity.csv"),("receipt",PUB/"receipt.json"),
                    ("source",ROOT/"deep_audit.py")):
            self.assertEqual(audit[k],sha(p))
        self.assertNotIn("/*DATA*/null",build())

    def test_recompute_tables(self):
        for db, ref in read("summary.json").items():
            group = lambda name:[r for r in rows(name+".csv") if r["cohort"]==db]
            blocks, selections, cases = group("blocks"),group("selections"),group("misses")
            self.assertEqual(len(blocks),80 if db=="st" else 73)
            self.assertEqual(len(selections),4*len(blocks))
            self.assertTrue(all(int(r["rank"])>18 for r in cases))
            self.assertEqual(summarize(blocks,selections),ref)
            self.assertAlmostEqual(sum(ref["variance"].values()),1.)
            for k in (5,10,20,30):
                self.assertAlmostEqual(ref[str(k)]["methods"]["random"]["capture"],k/100)
            audit = read("sensitivity.json")["report"][db]
            for limit in ("10","5","3"):
                group_rows = [r for r in group("sensitivity") if r["limit"]==limit]
                a = audit_summary(group_rows)
                for k in ("valid","actual","old","center","vs_previous","avg_vs_raw"):
                    self.assertEqual(a[k],audit[limit][k])
            self.assertEqual(audit["10"]["vs_previous"],ref["10"]["vs_previous"])
            self.assertLessEqual(audit["3"]["valid"],audit["5"]["valid"])
            self.assertLessEqual(audit["5"]["valid"],ref["valid"])
