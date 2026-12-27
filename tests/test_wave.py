import csv
import unittest
import numpy as np

from compare import contrast
from wave_data import split
from wave_eval import grouped, local_hits, read, sha, SEED, ROOT
from wave_features import encode
from wave_infer import rates, symmetric, MODEL_DIR


class WaveTest(unittest.TestCase):
    def test_no_train_test_overlap(self):
        stamp=read(MODEL_DIR/"training.json")
        a,b=[set(map(tuple, stamp[k])) for k in ("train","validation")]
        self.assertEqual((len(a),len(b),len(a&b)),(111,27,0))
        self.assertFalse(any(db=="edb" for db,_ in a|b))
        self.assertTrue(any({("mit","201"),("mit","202")}<=p for p in (a,b)))
        self.assertEqual([a,b],[set(p) for p in split(sorted(a|b))])

    def test_discrepancy_markers_cross_boundaries(self):
        sig=np.ones(7200)
        x=encode(sig,np.array([200,3590]),np.array([3601,5200]),2)
        np.testing.assert_array_equal(x.sum((0,2)),[0,2,2,1,1])

    def test_sign_invariance(self):
        x=np.random.default_rng(7).normal(size=(3,5,900)).astype("f")
        y=symmetric(x)
        self.assertEqual(y.shape,(3,2,10))
        x[:,0]*=-1
        np.testing.assert_allclose(y,symmetric(x))
        self.assertTrue((y>=0).all())

    def test_markers_ignore_waveform(self):
        x=np.zeros((2,5,900),dtype="f")
        model=MODEL_DIR/"markers.json"
        before=rates(x,model)
        x[:,0,:]=np.random.default_rng(83).normal(size=(2,900))
        np.testing.assert_array_equal(before,rates(x,model))

    def test_local_ties(self):
        y=np.zeros((1,2,10))
        y[0,1,6]=3
        self.assertAlmostEqual(local_hits(np.ones_like(y),y),.3)

    def test_sealed_results(self):
        first=MODEL_DIR/"results"
        receipt=read(first/"receipt.json")
        self.assertEqual(sha(MODEL_DIR/"prediction-lock.json"),receipt["lock"])
        for name,h in read(MODEL_DIR/"prediction-lock.json")["sources"].items():
            self.assertEqual(sha(ROOT/name),h)
        for name,h in receipt["results"].items():
            self.assertEqual(sha(first/name),h)
        with (first/"records.csv").open() as f:
            rows=grouped(list(csv.DictReader(f)))
        self.assertEqual(len(set(r["subject"] for r in rows)),79)
        self.assertEqual(contrast(rows,seed=SEED,candidate="wave",baseline="pooled"),
                         read(first/"comparisons.json")["pooled"])
