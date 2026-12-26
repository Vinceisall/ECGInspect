import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import confirm as c
from prepare import CACHE, SPLIT, STEP, N, unmatched, count
from study import evaluate,RESULTS


class ValidationRules(unittest.TestCase):
    def test_combined_masks(self):
        a=SimpleNamespace(sample=[0,5,8,10,20,30,35,40,55,61,75],
            symbol=["~","[","!","~","]","~","~","~","~","~","["],
            subtype=[3,0,0,48,0,0,16,-1,32,0,0])
        self.assertEqual(c.exclusions(a,100),[(5,30),(40,55),(75,100)])

    def test_half_open_no_cross_mask_matching(self):
        r=np.array([99,100,200,250,STEP-1])
        p=np.array([110,201,STEP+1])
        fn,fp=c.evaluate_events(r,p,2*STEP,[(100,200)])
        self.assertEqual((fn.sum(),fp.sum()),(2,0))
        a,b=c.evaluate_events(np.array([99]),np.array([101]),2*STEP,[(100,101)])
        self.assertEqual((a.sum(),b.sum()),(1,1))

    def test_legacy_and_tail(self):
        r=np.array([STEP-1,2*STEP,3*STEP,N*STEP+100])
        p=np.array([STEP,3*STEP+54,4*STEP,N*STEP+400])
        a,b=c.evaluate_events(r,p,N*STEP+500,[])
        fn,fp=unmatched(r,p)
        np.testing.assert_array_equal(a,count(fn))
        np.testing.assert_array_equal(b,count(fp))
        self.assertEqual((a.sum(),b.sum()),(1,1))

    def test_holdout_does_not_fit(self):
        fake={"id":(np.zeros((N,len(c.FEATURES))),np.ones(N),np.zeros(N),"lead")}
        model=json.loads((RESULTS/"dev_model.json").read_text())["models"]
        with patch("study.train",side_effect=AssertionError("fitted")):
            out=evaluate(fake,frozen=model)
        self.assertEqual(len(out["windows"]),N)
        self.assertEqual(len(out["metrics"]),32)

    def test_locked_sources(self):
        if not c.LOCK.exists():
            self.skipTest("Not frozen yet")
        c.check_lock()
        if (c.V/"first"/"receipt.json").exists():
            receipt=json.loads((c.V/"first"/"receipt.json").read_text())
            self.assertEqual(receipt["predictions"],c.sha(c.PLOCK))
            for filename,digest in receipt["files"].items():
                self.assertEqual(c.sha(c.V/"first"/filename),digest)

    @unittest.skipUnless((CACHE/"234.npz").exists(),"Requires development data")
    def test_dry_run_on_development_only(self):
        ids=[r for r in SPLIT["dev"] if c.subject(r)==r][:20]
        model=RESULTS/"dev_model.json"
        with tempfile.TemporaryDirectory() as path, patch.multiple(
                c,V=Path(path),RUN=Path(path)/"run",MODEL=model,PART=ids,
                LOCK=Path(path)/"protocol.json",PLOCK=Path(path)/"predictions.json"):
            c.LOCK.write_text("test")
            c.RUN.mkdir()
            pred=[]
            fingerprints={}
            for rid in ids:
                with np.load(CACHE/(rid+".npz")) as z:
                    data=dict(x=z["features"],primary=z["primary"],secondary=z["secondary"],
                              length=np.array(len(z["signal"])),lead=z["lead"])
                fingerprints[rid]=c.fingerprint(data)
                np.savez(c.RUN/(rid+".npz"),**data)
                pred.extend(c.scores(rid,data,json.loads(model.read_text())["models"]))
            c.table(c.RUN/"scores.csv",pred)
            c.save_json(c.PLOCK,dict(protocol=c.sha(c.LOCK),scores=c.sha(c.RUN/"scores.csv"),
                                     windows=len(pred),arrays=fingerprints))
            with patch("builtins.print"):
                c.run(False)
                c.run(True)
            with self.assertRaisesRegex(ValueError,"already exist"):
                c.run(False)
            with (c.RUN/"scores.csv").open("a") as f:
                f.write("changed")
            with self.assertRaisesRegex(ValueError,"Prediction mismatch"):
                c.verify_predictions()

