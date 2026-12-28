"""The tabular audits run without raw signals. Gradient tests require the training extra."""
import csv
import unittest

import numpy as np
import rank_study as first
import rank_later_study as later
from rank_overlap import audit
from rank_input import ROOT, PUB, sha, read
from rank_demo import build

try:
    import torch
    from rank_train import inclusion, objective, ContextNet
except ModuleNotFoundError as exc:
    if exc.name!="torch":
        raise
    torch = None


@unittest.skipIf(torch is None,"Install the optional CPU trainer")
class Gradients(unittest.TestCase):
    def test_threshold(self):
        s = torch.linspace(-4,4,36,dtype=torch.double).reshape(2,18).requires_grad_()
        self.assertTrue(torch.autograd.gradcheck(lambda x:inclusion(x,4),s))
        mask = inclusion(s,4)
        torch.testing.assert_close(mask.sum(-1),s.new_tensor([4.,4.]))
        torch.testing.assert_close(mask,inclusion(s+31,4))
        torch.testing.assert_close(inclusion(s*0,9),torch.full_like(s,.5))
        torch.testing.assert_close(torch.autograd.grad(mask.sum(),s)[0],torch.zeros_like(s))

    def test_bad_budget(self):
        for k in (0,180,181):
            with self.assertRaises(ValueError):
                inclusion(torch.zeros(180),k)

    def test_no_events_and_direction(self):
        rate = torch.ones(180,2,10,requires_grad=True)
        y = torch.zeros_like(rate)
        loss = objective(rate,y,"pure")
        self.assertEqual(loss.item(),0)
        self.assertEqual(torch.autograd.grad(loss,rate)[0].abs().sum().item(),0.)
        y[0,0,1] = 2
        g = torch.autograd.grad(objective(rate,y,"pure"),rate)[0]
        self.assertTrue((g[0]<0).all() and (g[1:]>0).all())

    def test_first_layer(self):
        torch.manual_seed(15)
        net = ContextNet()
        rate,_ = net(torch.randn(180,5,3600),torch.randn(180,5))
        y = torch.zeros_like(rate)
        y[1,0,2] = 3
        objective(rate,y,"pure").backward()
        self.assertGreater(net.blocks[0][0].weight.grad.abs().sum().item(),0)
        self.assertIsNone(net.noise.weight.grad)


class RankAudit(unittest.TestCase):
    def test_tables_and_linkage(self):
        for stage,folder in [(first,PUB),(later,PUB/"later")]:
            summary = read(folder/"summary.json")
            lock = read(folder/"prediction-lock.json")
            self.assertEqual(summary["lock"],sha(folder/"prediction-lock.json"))
            self.assertEqual(summary["table"],sha(folder/"records.csv"))
            for file,h in lock["sources"].items():
                self.assertEqual(sha(ROOT/file),h,file)
            with (folder/"records.csv").open(encoding="utf8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows),510)
            for row in rows:
                for m in stage.METHODS:
                    self.assertLessEqual(int(row[m]),int(row["oracle"]))
                    self.assertEqual(int(row[m])-int(row[stage.ARMS[0]]),
                                     int(row[m+"_entered"])-int(row[m+"_left"]))
            links = read(PUB/"overlap.json")["links"]
            self.assertEqual(len(links),10)
            x = audit(rows,links) if stage==first else later.audit(rows,links)
            actual = stage.analyze(rows)
            if stage==first:
                self.assertEqual(x,read(PUB/"overlap.json")["results"])
            else:
                actual.update(x)
            self.assertEqual(actual,summary["results"])
            self.assertEqual(x["linked"]["18"]["methods"]["ratio"]["paired"]["groups"],149)
            self.assertEqual(x["excluded"]["18"]["records"],160)

    def test_selected_examples(self):
        self.assertNotIn("/*CASES*/null",build())
        for stage in read(PUB/"examples.json")["stages"]:
            for ex in stage["examples"]:
                for k,case in ex["cases"].items():
                    delta = 0
                    for row in case["items"]:
                        self.assertNotEqual(row["old"]<=int(k),row["new"]<=int(k))
                        delta += (row["fn"]+row["fp"])*(1 if row["new"]<=int(k) else -1)
                    self.assertEqual(delta,case["new"]-case["old"])
