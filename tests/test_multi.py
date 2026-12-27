import csv
import json
import unittest
from unittest.mock import patch

from multi_model import context, predict, PUB, ARMS, SEEDS
from multi_data import challenge, BANKS, N, STEP
from multi_predict import sources, sha, read, ROOT
from multi_study import comparisons, localization, ranked, np
from multi_audit import summarize
from multi_demo import build


def records(name):
    with (PUB/(name+".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


class MultiTests(unittest.TestCase):
    def test_context_and_polarity(self):
        rng = np.random.default_rng(14)
        a = rng.normal(size=4*STEP)
        x = rng.normal(size=(4,5,900)).astype("f")
        spec = context(a,4)
        np.testing.assert_allclose(spec,context(-a,4))
        y = x.copy()
        y[:,0] *= -1
        rate,p,_ = predict(x,spec)
        np.testing.assert_array_equal(rate,predict(y,spec)[0])
        np.testing.assert_allclose(p.sum(1),1,atol=2e-7)
        self.assertEqual(rate.shape,(4,2,10))
        self.assertTrue(np.all(rate>=0))
        with self.assertRaises(ValueError):
            context(a[:-1],4)
        with self.assertRaises(ValueError):
            context(a*np.nan,4)

    def test_spectral_ablation(self):
        x = np.zeros((2,5,900),dtype="f")
        for m in ARMS:
            rates = [predict(x,np.full((2,5),v,dtype="f"),m)[0] for v in (0.,1.)]
            self.assertEqual(np.array_equal(*rates),m in ("plain","aug"))

    def test_noise_time_split_ramp_and_snr(self):
        a,b,c = BANKS.values()
        self.assertTrue(a[1]<=b[0] and b[1]<=c[0])
        rng = np.random.default_rng(51)
        x = rng.normal(size=N*STEP)
        with patch("multi_data.bank",return_value=rng.normal(size=(N*STEP,2))):
            y,mask = challenge(x,"test",0)
            np.testing.assert_array_equal(y,challenge(x,"test",0)[0])
        self.assertEqual(np.bincount(mask).tolist(),[150,10,10,10])
        diff = (y-x).reshape(N,STEP)
        np.testing.assert_array_equal(diff[mask==0],0)
        np.testing.assert_array_equal(diff[:,[0,-1]],0)
        power = (diff[mask>0]**2).mean(1)
        np.testing.assert_allclose(10*np.log10(x.reshape(N,STEP)[mask>0].var(1)/power),6)

    def test_selection_and_locks(self):
        lock = read(PUB/"prediction-lock.json")
        self.assertEqual(sources(),lock["sources"])
        self.assertEqual(len(lock["records"]),80)
        summary = read(PUB/"summary.json")
        self.assertEqual(sha(PUB/"prediction-lock.json"),summary["lock"])
        for n,h in summary["outputs"].items():
            self.assertEqual(sha(PUB/n),h)
        for seed in SEEDS:
            hist = read(PUB/f"history-{seed}.json")
            self.assertEqual(hist["inputs"],sha(PUB/"inputs.json"))
            for arm in ARMS:
                best = max(hist[arm],key=lambda r:r["mean"])
                self.assertEqual(read(PUB/f"{arm}-{seed}.json")["epoch"],best["epoch"])

    def test_paired_results_from_tables(self):
        summary = read(PUB/"summary.json")["results"]
        for name in ("natural","mixed"):
            self.assertEqual(summary[name],comparisons(records(name)))
        views = read(PUB/"ranks.json")
        for row,r in zip(views,records("mixed"),strict=True):
            self.assertEqual(r["record"],row["record"])
            for k,order in row["ranks"].items():
                self.assertEqual(sorted(order),list(range(180)))
                if k in ("noise","spectral"):
                    self.assertEqual(int(r[k+"_hits"]),sum(bool(row["labels"][i]) for i in order[:30]))
        self.assertEqual(summary["localization"],localization(records("mixed"),views))
        np.testing.assert_array_equal(ranked(np.array([1,1,2])),[2,0,1])

    def test_posthoc_and_replay(self):
        d = read(PUB/"transitions.json")
        self.assertEqual(d["source"],sha(ROOT/"multi_audit.py"))
        self.assertEqual(d["lock"],sha(PUB/"prediction-lock.json"))
        self.assertEqual(d["table"],sha(PUB/"transitions.csv"))
        self.assertEqual(d["results"],summarize(records("transitions")))
        html = build()
        self.assertNotIn("/*DATA*/null",html)
        self.assertIn("多任务",html)
        self.assertEqual(len(json.loads(html.split("const data=")[1].split(";\n")[0])["rows"]),80)
