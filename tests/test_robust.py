import csv
import unittest
from unittest.mock import patch

from robust_data import PUB, RUN, SEEDS, ARMS, FS, STEP, N, np, versions
from robust_model import encode_hidden, infer, explain
from robust_demo import gradients, build
from robust_distance import calculate
from robust_study import read, sha, sources, paired, analyze, order
from multi_model import forward

try:
    import torch
except ImportError:
    torch = None


class RobustTests(unittest.TestCase):
    def test_read_only_branch(self):
        from isolated_model import frozen, explain as classify
        from multi_model import context
        rng = np.random.default_rng(201)
        x = rng.normal(size=(5,5,900)).astype("f")
        raw = rng.normal(size=STEP*5)
        paths = sorted(PUB.glob("single-*.json"))
        rate,_,_ = infer(x,context(raw,5),paths)
        out = classify(x,raw)
        np.testing.assert_array_equal(out["rates"],rate)
        np.testing.assert_allclose(np.sum(out["prob"],1),1,atol=2e-6)

    def test_external_isolation(self):
        from isolated_eval import summarize, sources as extra_sources, labels
        report = read(PUB/"isolation.json")
        self.assertEqual(extra_sources(),read(PUB/"isolation-lock.json")["sources"])
        self.assertEqual(sha(PUB/"isolation-lock.json"),report["lock"])
        self.assertEqual(sha(PUB/"isolation.csv"),report["table"])
        with (PUB/"isolation.csv").open(encoding="utf8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows),540)
        self.assertEqual(report["results"],summarize(rows))
        self.assertEqual(report["identical"],324000)
        with patch("multi_data.bank",return_value=np.random.default_rng(3).normal(size=(N*STEP,2))):
            from multi_data import challenge
            _,mask = challenge(np.sin(np.arange(N*STEP)),"test",649)
        np.testing.assert_array_equal(labels(49),mask)

    def test_activation_tap_and_parity(self):
        rng = np.random.default_rng(52)
        x = rng.normal(size=(35,5,900)).astype("f")
        s = rng.normal(size=(35,5)).astype("f")
        path = PUB/"both-7411.json"
        r,p,h = encode_hidden(x,s,path)
        a,b = forward(x,s,path)
        np.testing.assert_array_equal(r,a)
        np.testing.assert_array_equal(p,b)
        self.assertEqual(h.shape,(35,24,10))
        self.assertLess(max(d["rate"] for d in read(PUB/"training.json")["parity"].values()),3e-5)

    def test_polarity_and_unit_vectors(self):
        x = np.random.default_rng(32).normal(size=(5,5,900)).astype("f")
        s = np.zeros((5,5),dtype="f")
        path = PUB/"joint-7412.json"
        r,p,_,h = infer(x,s,[path],latent=True)
        np.testing.assert_allclose(np.linalg.norm(h,axis=2),1,atol=2e-6)
        x[:,0] *= -1
        np.testing.assert_array_equal(r,infer(x,s,[path])[0])
        np.testing.assert_allclose(p.sum(1),1,atol=1e-6)

    def test_stress_dose(self):
        rng = np.random.default_rng(15)
        x = rng.normal(size=N*STEP)
        with patch("multi_data.bank",return_value=rng.normal(size=(N*STEP,2))):
            data,mask = versions(x,"st",0)
        self.assertEqual(np.bincount(mask).tolist(),[150,10,10,10])
        for name,snr in (("db0",0),("db6",6),("db12",12)):
            delta = (data[name]-x).reshape(N,STEP)
            np.testing.assert_array_equal(delta[mask==0],0)
            power = (delta[mask>0]**2).mean(1)
            np.testing.assert_allclose(10*np.log10(x.reshape(N,STEP)[mask>0].var(1)/power),snr,atol=1e-9)
        np.testing.assert_allclose(data["db12"]-x,(data["db0"]-x)*10**(-.6),atol=1e-12)

    def test_subject_clusters_and_ties(self):
        rows = [dict(db=k,person=p) for k,p in [("st","1"),("edb","1"),("edb","1")]]
        d = paired(rows,[1,1,-1],[1,2,2])
        self.assertEqual(d["groups"],2)
        self.assertEqual(d["ci"],[.2,.2])
        self.assertEqual(d["positive"],1)
        self.assertIsNone(paired(rows,[0]*3,[0]*3)["ci"])
        np.testing.assert_array_equal(order(np.zeros(N)),np.arange(N))

    def test_logs_and_last_epoch(self):
        d = gradients()
        for m in ARMS:
            for seed in SEEDS:
                self.assertEqual(read(PUB/f"{m}-{seed}.json")["epoch"],8)
            if m!="single":
                for v in d[m][0]:
                    self.assertEqual(v["n"],3768)
                    self.assertEqual(v["residual"],0 if m in ("both","project") else v["negative"])

    def test_locked_tables(self):
        lock = read(PUB/"prediction-lock.json")
        self.assertEqual(lock["sources"],sources())
        self.assertEqual(len(lock["records"]),170)
        report = read(PUB/"summary.json")
        self.assertEqual(report["lock"],sha(PUB/"prediction-lock.json"))
        self.assertEqual(report["table"],sha(PUB/"paired.csv"))
        with (PUB/"paired.csv").open(encoding="utf8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows),680)
        for row in rows:
            for m in ARMS:
                self.assertLessEqual(int(row[m+"_incident18"]),int(row["incident"]))
                self.assertEqual(sum(int(row[m+"_kind"+str(i)]) for i in (1,2,3)),int(row[m+"_incident18"]))
        def compare_dict(a,b):
            if isinstance(a,dict):
                self.assertEqual(set(a),set(b))
                for key in a:
                    compare_dict(a[key],b[key])
            elif isinstance(a,(list,float)):
                np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-12)
            else:
                self.assertEqual(a,b)
        compare_dict(report["results"],analyze(rows))
        audit = read(PUB/"distance.json")
        self.assertEqual(audit["source"],sha(PUB.parent/"robust_distance.py"))
        self.assertEqual(audit["table"],report["table"])
        compare_dict(audit["results"],calculate(rows))
        self.assertNotIn("/*DATA*/null",build())


@unittest.skipIf(torch is None,"Optional training backend")
class GradientTests(unittest.TestCase):
    def test_projection_orthogonal_and_zero(self):
        from robust_grad import project
        g = torch.tensor([2.,0.])
        a = torch.tensor([-3.,4.])
        torch.testing.assert_close(project(g,a)[0],torch.tensor([0.,4.]))
        torch.testing.assert_close(project(-g,a)[0],a)
        torch.testing.assert_close(project(g*0,a)[0],a)
        torch.testing.assert_close(project(g,a,False)[0],a)

    def test_unprojected_matches_exact_sum(self):
        from robust_grad import update
        from robust_train import PairedNet
        torch.manual_seed(151)
        net = PairedNet()
        rate,z = net(torch.randn(4,5,900),torch.randn(4,5))
        a,b = rate.mean(),.01*z.square().mean()
        expected = torch.autograd.grad(a+b,tuple(net.parameters()),retain_graph=True)
        update(net,a,b,False)
        for p,v in zip(net.parameters(),expected,strict=True):
            torch.testing.assert_close(p.grad,v,rtol=1e-4,atol=1e-6)

    def test_directional_pair_and_mask(self):
        from robust_grad import pair_loss
        h = torch.randn(4,24,150)
        y = torch.zeros(4,2,10)
        l = torch.tensor([0,0,1,1])
        y[2,0,0] = 1
        y[1,0,0] = y[3,1,0] = 1
        stable,loss = pair_loss(h,y,y,l)
        self.assertEqual(float(stable),0)
        self.assertLess(float(loss),float(pair_loss(h,y.flip(0),y,l)[1]))
        self.assertEqual(sum(float(z) for z in pair_loss(h,y,y,l*0)),0)

    def test_equal_sampling(self):
        from robust_train import batch_ids
        for epoch in range(0,8,2):
            idx = np.concatenate([batch_ids(19980,j,7411) for j in (epoch,epoch+1)])
            np.testing.assert_array_equal(np.sort(idx),np.arange(19980))
