import csv
import unittest
from pathlib import Path
import json
import hashlib
import numpy as np

from risk_fit import calibrate
from risk_model import decision, interval, conformal_cut
from risk_demo import build
from risk_study import sources

ROOT=Path(__file__).resolve().parents[1]
PUB=ROOT/'risk'


def read(name):
    return json.loads((PUB/name).read_bytes())


def table(name):
    with (PUB/name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


class RiskDecision(unittest.TestCase):
    def test_margin_veto_despite_positive_average(self):
        draws=np.array([[1,2]]*8+[[1,0]]*2)
        p=decision([2,1],[1,2],draws,1)
        self.assertGreater(np.mean(draws[:,1]-draws[:,0]),0)
        self.assertEqual(p["order"],[0,1])
        self.assertEqual(p["pairs"][0]["votes"],8)
        self.assertEqual(p["accepted"],0)
        self.assertEqual(decision([2,1],[1,2],np.ones((2,2)),1)["accepted"],0)

    def test_pairing_and_ties(self):
        p=decision([5,4,3,2,1],[2,1,4,5,3],[[2,1,4,5,1]]*5,3)
        self.assertEqual([(r["incoming"],r["outgoing"]) for r in p["pairs"]],[(3,1),(4,0)])
        self.assertEqual(p["order"][:3],[3,2,0])
        self.assertEqual(p["accepted"],1)
        self.assertEqual(decision([1,1],[1,1],np.ones((2,2)),1)["order"],[0,1])

    def test_queue_is_permutation(self):
        rng=np.random.default_rng(13)
        for n in (1,10,180):
            a,b=rng.random((2,n))
            for k in {1,max(1,n//5),n}:
                p=decision(a,b,np.stack([b,b]),k)
                self.assertEqual(sorted(p["order"]),list(range(n)))
                self.assertEqual(set(p["order"][:k]),set(np.argsort(-b)[:k]))
                self.assertEqual(len(p["pairs"]),p["accepted"])
        with self.assertRaises(ValueError):
            decision([1],[2],[[1],[np.nan]],1)

    def test_conformal_rank_and_count_support(self):
        self.assertEqual(conformal_cut(range(1,41)),37)
        self.assertEqual(interval(0,.3),[0,1])
        self.assertEqual(interval(8,1),[5,11])
        self.assertEqual(interval(8,1,False),[7,9])
        for r in ([1]*8, [-1]*40, [float("nan")]*40):
            with self.assertRaises(ValueError):
                conformal_cut(r)

    def test_provenance(self):
        stamp,receipt=read("prediction-lock.json"),read("receipt.json")
        self.assertEqual(stamp["sources"],sources())
        self.assertEqual(len(stamp["records"]),164)
        for n,h in {**receipt["results"],"prediction-lock.json":receipt["lock"]}.items():
            self.assertEqual(hashlib.sha256((PUB/n).read_bytes()).hexdigest(),h)
        self.assertNotIn("/*DATA*/null",build())

    def test_intervals_outside_calibration(self):
        c=calibrate()
        cfg=read("bundle.json")
        self.assertEqual(len(cfg["members"]),128)
        for key,value in c.items():
            self.assertEqual(cfg[key],value)
        rows=table("intervals.csv")
        st=[r["record"][:-1] for r in rows if r["cohort"]=="st"]
        self.assertEqual(len(set(st)),40)
        self.assertFalse(set(st)&set(cfg["subjects"]))
        self.assertEqual(len(rows),123)
        for r in rows:
            self.assertEqual(int(r["valid"]),180)
            for name in ("scaled","plain"):
                lo,hi=interval(float(r["mu"]),cfg[name],name=="scaled")
                self.assertEqual([lo,hi],[int(r[name+"_lo"]),int(r[name+"_hi"])])
                self.assertEqual(int(r[name+"_hit"]),int(lo<=int(r["actual"])<=hi))

    def test_decisions_reconcile(self):
        rows=table("blocks.csv")
        changes=table("changes.csv")
        for key,report in read("summary.json").items():
            for pct in ("5","10","20","30"):
                group=[r for r in rows if r["budget"]==pct and r["cohort"]==key]
                loss=lambda m:sum(max(0,int(r["cnn"])-int(r[m])) for r in group)
                self.assertEqual(len(group),report[pct]["blocks"])
                self.assertAlmostEqual((loss("adaptive")-loss("risk"))/len(group),report[pct]["mean_loss_reduction"])
                for r in group:
                    self.assertEqual(r["accepted"],r["risk_swaps"])
                    if pct!="10":
                        continue
                    pairs=[p for p in changes if all(p[k]==r[k] for k in ("cohort","record","block"))]
                    self.assertEqual(len(pairs),int(r["proposed"]))
                    for p in pairs:
                        self.assertEqual(p["accepted"]=="True",float(p["lower"])>0)
                    for method,check in (("adaptive",lambda p:True),("risk",lambda p:p["accepted"]=="True"),
                                         ("mean",lambda p:float(p["mean"])>0)):
                        self.assertEqual(int(r[method])-int(r["cnn"]),sum(int(p["true_gain"]) for p in pairs if check(p)))
