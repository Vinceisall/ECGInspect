"""Gradient identities, counterexamples, cluster audit and label-free API invariants."""
import csv
import unittest
import numpy as np
from cost_model import ROOT, PUB, SEEDS, MODELS, TRAIN, THRESHOLD
from cost_study import analyze, decision, measure, cluster_metrics, N, STEP
from cost_swap_study import analyze as swaps
from cost_demo import build
from transfer_study import read
from confirm import sha

try:
    import torch
    from cost_train import costs, objective
    from cost_swap_train import exchanges, penalty
    from rank_train import inclusion
except ModuleNotFoundError as exc:
    if exc.name!="torch":
        raise
    torch = None


@unittest.skipIf(torch is None,"Optional CPU trainer required")
class CostGradients(unittest.TestCase):
    def test_linear_is_unnormalized_regret(self):
        y = torch.zeros((2,3*180,2,10),dtype=torch.float64)
        y[:,0,0,0] = 1
        y[:,180,0,0] = 20
        weights = costs(y,"linear")
        self.assertEqual(float(weights[0,2]),0.)
        self.assertAlmostEqual(float(weights[0,1]/weights[0,0]),20.)
        self.assertAlmostEqual(float(costs(y,"sqrt")[0,1]/costs(y,"sqrt")[0,0]),20**.5)
        rates = torch.ones((180,2,10),dtype=torch.float64,requires_grad=True)
        scores = torch.log(rates.sum((1,2))+1e-5)
        for i,t in enumerate(y[0].split(180)):
            w = weights[0,i]
            actual = w*objective(rates,t,"pure")
            counts = t.sum((1,2))
            expected = (counts.topk(18).values.sum()-inclusion(scores)@counts)/7
            torch.testing.assert_close(actual,expected)
            g = torch.autograd.grad(actual,rates,retain_graph=True)[0]
            h = torch.autograd.grad(expected,rates,retain_graph=True)[0]
            torch.testing.assert_close(g,h)

    def test_pair_gains_exactly_decompose_hard_gap(self):
        gen = torch.Generator().manual_seed(751)
        for k in (1,9,18,36,179):
            for _ in range(25):
                score = torch.randint(0,7,(180,),generator=gen)
                y = torch.randint(0,8,(180,),generator=gen)
                a,b = exchanges(score,y,k)
                base = torch.argsort(score,descending=True,stable=True)[:k]
                self.assertTrue((y[a]>y[b]).all())
                self.assertEqual(set(a.tolist())&set(b.tolist()),set())
                self.assertEqual(int((y[a]-y[b]).sum()),int(y.topk(k).values.sum()-y[base].sum()))

    def test_penalty_improves_incoming_score_and_ignores_equal_gain(self):
        rates = torch.ones(180,2,10,requires_grad=True)
        y = torch.zeros(180)
        self.assertEqual(penalty(rates,y,"swap",10.).item(),0.)
        y[-1] = 5
        for m in ("uniform","swap"):
            grad = torch.autograd.grad(penalty(rates,y,m,10.),rates)[0]
            self.assertTrue((grad[-1]<0).all())
            self.assertTrue((grad[:18]>0).any())
            self.assertFalse(grad[18:-1].any())


class CostAudit(unittest.TestCase):
    def test_same_person_cancels_and_zero_denominator(self):
        rows = [dict(db="st",person=i) for i in ("01","01","02")]
        p = cluster_metrics(rows,np.array([2,-2,0]),np.array([3,4,0]))
        self.assertEqual((p["groups"],p["contributing"],p["positive"],p["negative"]),(2,1,0,0))
        # Omitting the zero-event cluster leaves a valid comparison.
        self.assertEqual(p["leave"],[0.,0.])
        empty = cluster_metrics(rows,np.zeros(3),np.zeros(3))
        self.assertIsNone(empty["ci"])
        self.assertIsNone(empty["leave"])
        self.assertIsNone(empty["macro"])

    def test_invalid_beats_are_not_replaced(self):
        d = {m:np.zeros((3,N)) for m in MODELS}
        d["primary"] = np.array([],int)
        valid = np.ones(N,bool)
        valid[0] = False
        rows = measure("st","s12341",20,d,(np.array([0,18*STEP+20]),[],valid))
        self.assertEqual((rows[1]["events"],rows[1]["oracle"],rows[1]["equal"],rows[1]["equal_invalid"]),
                         (1,1,0,1))

    def test_history_and_parity(self):
        for seed in SEEDS:
            h = read(PUB/f"history-{seed}.json")
            w = h["weights"]
            self.assertLess(w["equal"]["dense_mass"],w["sqrt"]["dense_mass"])
            self.assertLess(w["sqrt"]["dense_mass"],w["linear"]["dense_mass"])
            for m in TRAIN:
                self.assertEqual([v["updates"] for v in h[m]],[14]*6)
        for p in ("parity","swap-parity"):
            self.assertLess(max(read(PUB/(p+".json")).values()),5e-6)
        valid = read(PUB/"validation.json")
        self.assertEqual(len(valid["rows"]),27)
        for m,v in valid["methods"].items():
            for key in ("hard","soft"):
                self.assertAlmostEqual(sum(r["methods"][m][key] for r in valid["rows"].values()),v[key])

    def test_posthoc_quotas_and_public_totals(self):
        from cost_allocation import allocate, report
        s = np.repeat(np.array([[2.],[1.],[0.],[0.]]),180,axis=1)
        self.assertEqual(allocate(s).tolist(),[36,18,9,9])
        with (PUB/"allocation.csv").open(encoding="utf8") as f:
            rows = list(csv.DictReader(f))
        result = read(PUB/"allocation.json")
        self.assertEqual(result["results"],report(rows))
        for db in ("st","af"):
            r = [x for x in rows if x["db"]==db]
            for t in set(x["minute"] for x in r):
                q = [int(x["slots"]) for x in r if x["minute"]==t]
                self.assertEqual(sum(q),len(q)*18)
                self.assertTrue(min(q)>=9 and max(q)<=36)
            self.assertEqual(len(result["rounds"][db]),30)
            for m in result["results"][db]["arms"].values():
                self.assertLessEqual(m["flex"],result["results"][db]["bounded"])
                self.assertLessEqual(m["fixed"],result["results"][db]["upper"])

    def test_two_studies_recompute_from_public_data(self):
        self.assertNotIn("/*DATA*/null",build())
        for label,lock,report,analysis in [("records","prediction-lock","summary",analyze),
                                            ("swaps","swap-lock","swaps",swaps)]:
            d = read(PUB/(report+".json"))
            for f,h in read(PUB/(lock+".json"))["sources"].items():
                self.assertEqual(sha(ROOT/f),h,f)
            with (PUB/(label+".csv")).open(encoding="utf8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows),488*3)
            self.assertEqual(len({(r["db"],r["record"],r["minute"],r["budget"]) for r in rows}),len(rows))
            actual = analysis(rows)
            self.assertEqual(d["results"],actual)
            if label=="records":
                self.assertEqual(decision(actual),d["decision"])
            for db in ("st","af"):
                for k in ("9","18","36"):
                    obj = actual[db][k]
                    for m,v in obj["all"]["methods"].items():
                        b = obj["all"]["methods"]["equal" if label=="records" else "count"]
                        self.assertLessEqual(v["hits"],obj["all"]["oracle"])
                        self.assertEqual(v["hits"]-b["hits"],v["entered"]-v["left"])
                        self.assertEqual(v["hits"],sum(obj[s]["methods"][m]["hits"] for s in ("dense","other") if obj[s]))
                        self.assertEqual(v["paired"]["groups"],80 if db=="st" else 84)
