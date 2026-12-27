import csv
import unittest
import numpy as np
from transfer_model import adapt, describe, guarded, PROFILE, FIXED, CONTEXT
from transfer_study import PUB, sources, support, paired, read, sha, FS, STEP, N


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.rates=np.linspace(.001,3.,20)
        self.x=np.zeros((20,5,900))
        self.x[:,1:3,40::75]=1
        for peak in range(40,900,75):
            self.x[:,0,peak-3:peak+4]=[0,.3,1,3,1,.3,-.5]

    def test_polarity_invariance_and_repeated_inference(self):
        x=self.x
        x[1,2,40]=0
        x[1,3,40]=1
        pred,info=adapt(x,self.rates)
        self.assertFalse(info["fallback"])
        self.assertEqual(info["anchors"],239)
        x[:,0]*=-1
        other,_=adapt(x,self.rates)
        np.testing.assert_allclose(pred,other)
        self.assertEqual(info["rr_ms"],833)

    def test_record_context_changes_local_correction(self):
        z,_=describe(self.x,self.rates)
        altered=self.x.copy()
        altered[3:,0]*=4
        altered[3:,1:3]=0
        altered[3:,1:3,40::60]=1
        v,_=describe(altered,self.rates)
        np.testing.assert_allclose(z[:3,:len(FIXED)],v[:3,:len(FIXED)])
        self.assertFalse(np.allclose(z[:3],v[:3]))
        np.testing.assert_allclose(describe(self.x,self.rates)[0],z)

    def test_flat_or_short_record_falls_back(self):
        for x in [self.x[:2],np.zeros_like(self.x)]:
            r=self.rates[:len(x)]
            pred,t=adapt(x,r)
            self.assertTrue(t["fallback"])
            np.testing.assert_allclose(pred,guarded(r,read(PROFILE)["exponent"]))

    def test_valid_windows_and_boundaries(self):
        ref=np.arange(-FS,N*STEP+FS,FS)
        ok=support(ref,[(STEP,2*STEP)])
        self.assertEqual(np.flatnonzero(~ok).tolist(),[1])
        ref=ref[(ref<=3*STEP)|(ref>=5*STEP)]
        self.assertEqual(np.flatnonzero(~support(ref,[])).tolist(),[3,4])
        self.assertFalse(support(np.array([],int),[]).any())

    def test_group_bootstrap_and_denominators(self):
        result=paired(["s20271","s20272","s20021"],[1.,-2.,2.],[1.,1.,2.])
        self.assertEqual(result["people"],2)
        self.assertEqual(result["wins"],1)
        self.assertAlmostEqual(result["delta"],.25)
        self.assertEqual(result["ci"],[-.5,1.])

    def test_model_dimensions_and_inputs(self):
        model=read(PROFILE)
        self.assertEqual(model["names"],list(FIXED+CONTEXT))
        self.assertEqual(len(model["weights"]),len(FIXED)+len(CONTEXT))
        with self.assertRaises(ValueError):
            adapt(self.x, self.rates[:-1])
        with (PUB/"development.csv").open() as f:
            rows=list(csv.DictReader(f))
        self.assertEqual({r["test"] for r in rows},{"mit","svdb","incart","af"})

    def test_replication_groups_by_record(self):
        folder=PUB/"replication"
        receipt=read(folder/"receipt.json")
        self.assertEqual(receipt["lock"],sha(folder/"prediction-lock.json"))
        from transfer_replication import config
        self.assertEqual(config(),read(folder/"prediction-lock.json")["sources"])
        for name,digest in receipt["results"].items():
            self.assertEqual(sha(folder/name),digest)
        with (folder/"records.csv").open() as f:
            rows=[r for r in csv.DictReader(f) if r["method"]=="adaptive"]
        self.assertEqual(len(rows),84)
        self.assertEqual(len(set(r["record"] for r in rows)),7)
        summary=read(folder/"summary.json")
        self.assertEqual(summary["gain"]["people"],7)
        self.assertAlmostEqual(sum(float(r["covered"]) for r in rows),summary["methods"]["adaptive"]["covered"])

    def test_published_transfer_results(self):
        stamp=read(PUB/"prediction-lock.json")
        self.assertEqual(stamp["sources"],sources())
        self.assertEqual(len(stamp["records"]),86)
        receipt=read(PUB/"receipt.json")
        self.assertEqual(receipt["lock"],sha(PUB/"prediction-lock.json"))
        for name,digest in receipt["results"].items():
            self.assertEqual(sha(PUB/name),digest)
        with (PUB/"records.csv").open() as f:
            rows=list(csv.DictReader(f))
        summary=read(PUB/"summary.json")["main"]
        for method,stats in summary["methods"].items():
            items=[r for r in rows if r["method"]==method]
            self.assertEqual(len(items),86)
            self.assertEqual(len({r["subject"] for r in items}),80)
            self.assertEqual(sum(int(r["valid"]) for r in items),summary["valid"])
            self.assertAlmostEqual(sum(float(r["loss_sum"]) for r in items)/summary["valid"],stats["deviance"])
            self.assertAlmostEqual(sum(float(r["covered"]) for r in items),stats["covered"])
