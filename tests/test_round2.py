import csv
import unittest

import numpy as np

from batch import POLICIES, SEED, batches, report, select, simulate
from local_rr import evidence, local_features, neighborhood, simple_rules
from prepare import CACHE, N, SPLIT, STEP, subject
from round2 import METHODS, expanded_dev
from study import RESULTS


def read(name):
    with (RESULTS/name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


class LocalTiming(unittest.TestCase):
    def test_context_excludes_edited_intervals(self):
        self.assertEqual(neighborhood([100,2,3,100],2)[1],100)
        self.assertEqual(neighborhood([100,200,100],1)[1],100)

    def test_long_interval(self):
        _,(p,g)=evidence([0,100,300,400])
        self.assertEqual(p[np.argmax(g)],200)
        self.assertAlmostEqual(max(g),np.log(2))

    def test_cross_window_merge(self):
        p=np.array([STEP-160,STEP-60,STEP-10,STEP+40,STEP+140])
        x=local_features(p,p)
        self.assertAlmostEqual(x[0,2],np.log(2))
        self.assertEqual(x[1,2],0)
        self.assertEqual(x[:,:2].sum(),0)

    def test_incomplete_record(self):
        for p in [[],[1],[1,201],[1,201,401]]:
            values=local_features(np.array(p),np.array(p))
            self.assertEqual(values.shape,(N,6))
            self.assertTrue(np.isfinite(values).all())
        with self.assertRaises(ValueError):
            evidence([0,1,1])

    def test_tie_break_preserves_first_rank(self):
        x=np.zeros((4,17))
        x[0,1]=.00001
        x[1:3,13]=3
        out=simple_rules(x)["ratio_local"]
        self.assertEqual(out.tolist(),[2,1,1,0])


class Allocation(unittest.TestCase):
    def test_separate_subjects(self):
        for seed in range(SEED,SEED+30):
            groups = list(batches(SPLIT["dev"],seed))
            self.assertEqual(sorted(sum(groups,[])),sorted(SPLIT["dev"]))
            self.assertEqual(sum(len(set(map(subject,g))) for g in groups),27)

    def test_bounds_and_ties(self):
        rng=np.random.default_rng(SEED)
        tie=rng.random((6,N))
        for scores in (np.zeros((6,N)),rng.normal(size=(6,N))):
            for policy,(minimum,maximum) in POLICIES.items():
                mask=select(scores,tie,policy)
                self.assertEqual(mask.sum(),108)
                self.assertTrue(np.all(mask.sum(axis=1)>=minimum))
                self.assertTrue(np.all(mask.sum(axis=1)<=maximum))
                np.testing.assert_array_equal(mask,select(scores,tie,policy))

    def test_two_records_against_exhaustive_search(self):
        rng=np.random.default_rng(SEED)
        scores=rng.random((2,N))
        sorted_scores=np.sort(scores)[:,::-1]
        for key,(lo,hi) in POLICIES.items():
            choices=[sorted_scores[0,:a].sum()+sorted_scores[1,:36-a].sum()
                     for a in range(37) if lo<=a<=hi and lo<=36-a<=hi]
            mask=select(scores,rng.random(scores.shape),key)
            self.assertAlmostEqual(scores[mask].sum(),max(choices))

    def test_counts(self):
        rows=read("batch_rounds.csv")
        self.assertEqual(len(rows),30*9)
        for r in rows:
            self.assertEqual(int(r["selected"]),504)
            self.assertLessEqual(int(r["covered"]),int(r["ceiling"]))
            self.assertEqual(int(r["errors"]),949)
        self.assertEqual([int(r["covered"]) for r in rows[:3]],[578,812,879])

    def test_posthoc_run(self):
        rows=read("stress_rounds.csv")
        self.assertEqual(len(rows),270)
        for r in rows:
            self.assertEqual((int(r["selected"]),int(r["errors"])),(468,350))
            self.assertLessEqual(int(r["covered"]),int(r["ceiling"]))

    def test_batch_comparison_attribution(self):
        rows=read("batch_records.csv")
        def covered(policy):
            return {r["record"]:int(r["covered_fn"])+int(r["covered_fp"])
                    for r in rows if r["method"]=="fusion" and r["policy"]==policy}
        a,b=covered("bounded"),covered("fixed")
        self.assertEqual(sum(a.values())-sum(b.values()),234)
        self.assertEqual(sum(a[k]-b[k] for k in ("108","208")),203)
        self.assertEqual({k for k in a if a[k]<b[k]},{"104","214"})

    def test_reference_consistency(self):
        labels={(r["record"],r["start_s"]):(int(r["fn"]),int(r["fp"]))
                for r in read("r2_windows.csv")}
        for row in read("batch_records.csv"):
            chosen=row["starts_s"].split()
            self.assertEqual(len(set(chosen)),int(row["selected"]))
            for j,key in enumerate(["covered_fn","covered_fp"]):
                self.assertEqual(sum(labels[row["record"],s][j] for s in chosen),int(row[key]))

    def test_ceiling_and_strata(self):
        rows=read("r2_metrics.csv")
        self.assertEqual({r["method"] for r in rows},set(METHODS))
        for r in rows:
            self.assertAlmostEqual(float(r["agree_covered"])+float(r["disagree_covered"]),float(r["covered"]))
            self.assertLessEqual(float(r["covered"]),float(r["ceiling"])+1e-8)
            if r["budget"]=="10":
                self.assertEqual(int(r["ceiling"]),639)
                self.assertEqual(int(r["agree_errors"]),34)
        original=read("dev_metrics.csv")
        for a in rows:
            if a["method"]=="fusion":
                b=next(t for t in original if t["method"]=="fusion" and t["budget"]==a["budget"])
                self.assertAlmostEqual(float(a["coverage"]),float(b["coverage"]))

    @unittest.skipUnless((CACHE/"234.npz").exists(),"Requires prepare.py")
    def test_out_of_fold_replay(self):
        data=expanded_dev()
        predicted=simulate(data,SEED)
        for a,b in zip(report(predicted),read("batch_rounds.csv")):
            self.assertEqual(a["covered"],int(b["covered"]))
        held=next(batches(list(data),SEED))
        for rid in held:
            x,fn,fp,lead=data[rid]
            data[rid]=(x,fn*0,fp*0,lead)
        replay=simulate(data,SEED)
        self.assertEqual([r["starts_s"] for r in predicted if r["record"] in held],
                         [r["starts_s"] for r in replay if r["record"] in held])


if __name__=="__main__":
    unittest.main()
