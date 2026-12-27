import csv
import unittest
from collections import Counter

from confirm import ROOT, sha, np
from deep_model import estimate
from guard_model import spectral, assess
from guard_predict import configuration
from guard_study import summarize as followup
from ood_model import extract, MODELS, PUB, distances, profile
from ood_fit import fit
from ood_study import paired, reserve, auc, summarize, BUDGETS
from ood_predict import mix, read, sources
from wave_infer import symmetric


def rows(name):
    with (PUB/name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


class OODTests(unittest.TestCase):
    def test_feature_extraction_preserves_predictions(self):
        x = np.random.default_rng(51).normal(size=(4,5,900)).astype("f")
        alt = x.copy()
        alt[:,0] *= -1
        for path in MODELS:
            bins,v = extract(x,path)
            np.testing.assert_allclose(bins,symmetric(x,path))
            np.testing.assert_allclose(v,extract(alt,path)[1])
            self.assertEqual(v.shape,(4,72))
        with self.assertRaises(ValueError):
            extract(x*np.nan,MODELS[0])

    def test_old_predictions_and_new_guards(self):
        r = np.random.default_rng(31)
        x = np.zeros((16,5,900),dtype="f")
        x[:,0] = r.normal(size=(16,900))
        x[:,1:3,30::80] = 1
        d = assess(x,np.repeat(x[:,0].ravel(),4))
        for k,v in estimate(x).items():
            if k!="raw":
                np.testing.assert_allclose(d[k],v)
        self.assertTrue(np.all((d["guard"]>=0)&(d["guard"]<=1)))
        np.testing.assert_array_equal(d["low"],d["members"].max(0)<.5)

    def test_mahalanobis_and_degenerate_channels(self):
        v = np.random.default_rng(9).normal(size=(40,6))
        v[:,-1] = 0
        cfg = fit(v)
        z = (v-v.mean(0))/np.maximum(v.std(0),1e-6)
        inv = np.linalg.inv(.9*z.T@z/len(v)+.1*np.eye(6))
        d,_ = distances(v,cfg)
        np.testing.assert_allclose(d**2,((z@inv)*z).sum(1))
        self.assertAlmostEqual(np.median(d)/cfg["median"],1.)

    def test_frequency_and_noise(self):
        t = np.arange(3600)/360
        sig = np.tile(np.sin(2*np.pi*11*t),(20,1))
        sig[5] += 2*np.sin(2*np.pi*42*t)
        score,band = spectral(sig.ravel(),20)
        self.assertEqual(np.argmax(score),5)
        self.assertEqual(band[5],4)
        x = np.sin(t)
        u = mix(x,np.cos(t))
        self.assertAlmostEqual(20*np.log10(x.std()/(u-x).std()),6.)
        with self.assertRaises(ValueError):
            mix(x,np.zeros_like(t))

    def test_no_duplicate_and_no_event(self):
        a = np.arange(180)
        for low in (a<0,a<2,a>0):
            q = reserve(dict(low=low,average=a,distance=-a),"distance")
            self.assertEqual(len(set(q)),18)
            np.testing.assert_array_equal(q[:14],a[::-1][:14])
        p = paired(["a","b"],[0,0],[0,0])
        self.assertIsNone(p["ci"])
        self.assertIsNone(p["delta"])
        self.assertEqual(auc([0,0],[0,0]),.5)
        self.assertEqual(auc([0,1],[2,3]),1.)

    def test_locks(self):
        first = read(PUB/"prediction-lock.json")
        second = read(PUB/"followup-lock.json")
        self.assertEqual(len(first["records"]),197)
        self.assertEqual(len(second["records"]),80)
        self.assertEqual(first["sources"],sources())
        self.assertEqual(second["sources"],configuration())
        self.assertTrue(all(first["signals"][k]!=v for k,v in second["signals"].items()))
        receipt = read(PUB/"receipt.json")
        self.assertEqual(receipt["lock"],sha(PUB/"prediction-lock.json"))
        self.assertEqual(receipt["scorer"],sha(ROOT/"ood_study.py"))
        for k,h in receipt["results"].items():
            self.assertEqual(sha(PUB/k),h)
        other = read(PUB/"followup.json")
        self.assertEqual(other["table"],sha(PUB/"followup.csv"))
        self.assertEqual(other["scorer"],sha(ROOT/"guard_study.py"))
        self.assertEqual(other["lock"],sha(PUB/"followup-lock.json"))
        self.assertEqual((profile()["train"],profile()["validation"]),(19980,4860))

    def test_published_scores_and_budget(self):
        blocks = rows("blocks.csv")
        self.assertEqual(len(blocks),197*3*len(BUDGETS))
        for db,part in read(PUB/"summary.json").items():
            for limit in ("5","3","10"):
                for b in BUDGETS:
                    subset = [r for r in blocks if r["cohort"]==db and r["budget"]==str(b)
                              and r["limit"]==limit]
                    for r in subset:
                        self.assertLessEqual(int(r["distance"]),min(int(r["events"]),int(r["slots"])))
                    self.assertEqual(summarize(subset),part[limit][str(b)])
        self.assertEqual(followup(rows("followup.csv")),read(PUB/"followup.json")["results"])

    def test_replay_locations(self):
        maps = read(PUB/"locations.json")
        self.assertEqual(maps["lock"],sha(PUB/"followup-lock.json"))
        for rec in rows("followup.csv"):
            item = maps["rows"][rec["record"]]
            self.assertEqual(Counter(item["mask"]),Counter({"0":150,"1":10,"2":10,"3":10}))
            for method in ("distance","spectral","deep","rough"):
                self.assertEqual(sorted(item[method]),list(range(180)))
                count = sum(item["mask"][i]!="0" for i in item[method][:30])
                self.assertEqual(count,int(rec[method+"_hits"]))
