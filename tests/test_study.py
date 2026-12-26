import csv
import unittest
from unittest.mock import patch

import numpy as np
from prepare import FS, N, STEP, TOL, SPLIT, CACHE, check_split, subject, count, features, unmatched
from study import RESULTS, evaluate, fit, inclusion, predict, read_set
from compare import contrast


class Rules(unittest.TestCase):
    def test_partitions(self):
        check_split()
        self.assertEqual(len(set(map(subject,SPLIT['dev']))),27)
        self.assertEqual(len(set(map(subject,SPLIT['test']))),20)
        self.assertEqual(subject("201"),subject("202"))

    def test_moving_pilot_invalid(self):
        with patch.dict(SPLIT, {"pilot":["102"]}):
            with self.assertRaises(ValueError):
                check_split()

    def test_tolerance(self):
        self.assertEqual(TOL,0.15*FS)
        left,right=unmatched([100,300],[154,355])
        self.assertEqual(left.tolist(),[300])
        self.assertEqual(right.tolist(),[355])

    def test_single_use(self):
        left,right=unmatched([100,110],[101])
        self.assertEqual((len(left),len(right)),(1,0))

    def test_boundary(self):
        a,b=unmatched([STEP-1],[STEP+2])
        self.assertEqual(len(a)+len(b),0)
        c=count([0,STEP-1,STEP,N*STEP])
        self.assertEqual((c[0],c[1],c.sum()),(2,1,3))

    def test_ties(self):
        np.testing.assert_allclose(inclusion([2,1,1,0],2),[1,.5,.5,0])
        for k in (0,1,18,180):
            np.testing.assert_allclose(inclusion(np.zeros(180),k),k/180)
        with self.assertRaises(ValueError):
            inclusion([1,2],3)

    def test_empty_detections(self):
        empty=np.array([],dtype=int)
        a=features(np.zeros(STEP*N),empty,empty)
        self.assertEqual(a.shape,(180,11))
        self.assertTrue(np.isfinite(a).all())

    def test_constant_features(self):
        x=np.ones((10,3))
        model=fit(x,np.arange(10))
        np.testing.assert_allclose(predict(model,x),4.5,rtol=1e-5)

    def test_same_subject_no_leakage(self):
        x=np.zeros((N,11))
        x[:,0]=np.arange(N)%4
        one=np.ones(N,dtype=int)
        data={rid:(x,one,one,"I") for rid in ["201","202","203"]}
        def scores():
            return [r['fusion'] for r in evaluate(data)['windows'] if r['record']=='201']
        before=scores()
        data["202"]=(x,one*100,one,"I")
        np.testing.assert_allclose(scores(),before)


class PublishedTables(unittest.TestCase):
    def test_subjects(self):
        with (RESULTS/"dev_subjects.csv").open() as f:
            out=contrast(list(csv.DictReader(f)))
        self.assertEqual(out["better"]+out["same"]+out["worse"]+out["no_errors"],27)
        self.assertAlmostEqual(out["micro_delta"],0.01208299,places=6)

    def test_pilot(self):
        with (RESULTS/"dev_windows.csv").open() as f:
            rows=[r for r in csv.DictReader(f) if r["record"] in SPLIT["pilot"]]
        self.assertEqual(len(rows),1440)
        self.assertEqual(sum(int(r["fn"]) for r in rows),404)
        self.assertEqual(sum(int(r["fp"]) for r in rows),324)
        row=next(r for r in rows if r["record"]=="105" and r["start_s"]=="1020")
        self.assertEqual((float(row["disagreement"]),int(row["fp"])),(0,1))

    @unittest.skipUnless((CACHE/"234.npz").exists(),"Run prepare.py for the integration check")
    def test_reproduce(self):
        tables=evaluate(read_set(SPLIT["dev"]))
        with (RESULTS/"dev_metrics.csv").open() as f:
            expected=list(csv.DictReader(f))
        self.assertEqual(len(expected),len(tables["metrics"]))
        for row,other in zip(tables["metrics"],expected):
            self.assertEqual(row["method"],other["method"])
            for key in ["coverage","macro","hit_rate","fn","fp"]:
                self.assertAlmostEqual(row[key],float(other[key]),places=6)


if __name__=="__main__":
    unittest.main()
