import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import httpx
import numpy as np

from inference import MODEL, InvalidRecord, analyze, identify
from prepare import DATA, STEP, CACHE
from server import make_app, start
from study import predict


def example(fs=250,seconds=62):
    """Synthetic isolated test pulses, never used for model evaluation."""
    t=np.arange(fs*seconds)/fs
    cycle=t%0.8
    y=1000*np.exp(-((cycle-.3)/.022)**2)+10*np.sin(t*2)
    wave=y.astype("<i2").tobytes()
    header=f"trial 1 {fs} {len(t)}\ntrial.dat 16 1000/mV 16 0 0 0 0 I\n"
    return header.encode(),wave


class Files(unittest.TestCase):
    def test_launcher_reuses_existing_service(self):
        with patch("urllib.request.build_opener") as opener, patch("webbrowser.open") as show, \
             patch("uvicorn.Server") as server:
            opener.return_value.open.return_value.__enter__.return_value.read.return_value = b'{"service":"ECGInspect"}'
            start(True)
            show.assert_called_once_with("http://127.0.0.1:8765/")
            server.assert_not_called()

    def test_resampling(self):
        h,w=example()
        _,clean,fs,n,known=identify(h,w,"trial")
        meta,blob=analyze(clean,w,fs,n,known)
        self.assertEqual((meta["windows"],len(blob)),(6,6*STEP*4))
        for seg in meta["segments"]:
            self.assertTrue(10<=len(seg["primary"])<=14)
            self.assertTrue(all(s//STEP==seg["index"] for s in seg["primary"]))

    def test_malformed(self):
        h,w=example()
        for header,data in [(h,w[:-1]),(h.replace(b"trial.dat",b"../other.dat"),w),
                            (h.replace(b"250 ",b"10 "),w),(h.replace(b" 16 ",b" 80 "),w)]:
            with self.assertRaises(InvalidRecord):
                identify(header,data,"trial")

    def test_no_constant_signal(self):
        h,w=example()
        _,clean,fs,n,known=identify(h,bytes(len(w)),"trial")
        with self.assertRaises(InvalidRecord):
            analyze(clean,bytes(len(w)),fs,n,known)

    def test_holdout_guard_without_reading_test_set(self):
        h,w=example()
        import hashlib
        with patch.dict("inference.KNOWN",{hashlib.sha256(w).hexdigest():"102"}):
            with self.assertRaisesRegex(InvalidRecord,"测试集"):
                identify(h,w,"trial")

    @unittest.skipUnless((CACHE/"105.npz").is_file(),"Requires sample cache")
    def test_annotation_free_matches_batch_features(self):
        w=(DATA/"105.dat").read_bytes()
        _,clean,fs,n,known=identify((DATA/"105.hea").read_bytes(),w,"105")
        self.assertEqual(known,"105")
        with patch("wfdb.rdann",side_effect=AssertionError("annotation leakage")):
            meta,blob=analyze(clean,w,fs,n,known)
        with np.load(CACHE/"105.npz") as z:
            np.testing.assert_allclose([s["score"] for s in meta["segments"]],
                                       predict(MODEL["models"]["fusion"],z["features"]),rtol=1e-8)
            np.testing.assert_allclose(np.frombuffer(blob,dtype="<f4"),z["signal"][:180*STEP],atol=1e-6)


class Api(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.db=Path(self.temp.name)/"library.sqlite3"
        self.client=self.create_client()

    def create_client(self):
        return httpx.AsyncClient(transport=httpx.ASGITransport(app=make_app(self.db)),
                                 base_url="http://127.0.0.1:8765",headers={"X-ECGInspect":"studio"})

    async def asyncTearDown(self):
        await self.client.aclose()
        self.temp.cleanup()

    async def upload(self):
        h,w=example()
        return await self.client.post("/api/import",files={"header":("trial.hea",h),"wave":("trial.dat",w)})

    async def test_delivery_and_origin(self):
        for p in ["/","/studio.css","/studio.js","/api/health"]:
            self.assertEqual((await self.client.get(p)).status_code,200)
        self.assertEqual((await self.client.post("/api/sample",headers={"origin":"http://elsewhere"})).status_code,403)
        self.assertEqual((await self.client.get("/api/records/199")).status_code,404)

    async def test_cnn_is_independent_of_revisions(self):
        rid=(await self.upload()).json()["id"]
        root=f"/api/records/{rid}"
        before=(await self.client.get(root+"/wave-scores")).json()
        ensemble=(await self.client.get(root+"/deep-scores")).json()
        self.assertEqual(np.asarray(ensemble["members"]).shape,(5,6))
        self.assertTrue(ensemble["fallback"])
        np.testing.assert_allclose(np.std(ensemble["members"],axis=0),ensemble["deep"])
        values=np.asarray(before["bins"])
        risk=before["risk"]
        self.assertTrue(risk["fallback"])
        self.assertIsNone(risk["interval"])
        self.assertIsNone(risk["bounds"])
        self.assertEqual(risk["plans"]["10"]["accepted"],0)
        self.assertEqual(risk["plans"]["100"]["k"],6)
        adaptation=before["transfer"]
        self.assertTrue(adaptation["fallback"])
        self.assertAlmostEqual(adaptation["total"],sum(adaptation["windows"]))
        c=before["calibration"]
        self.assertAlmostEqual(c["raw"],float(values.sum()))
        self.assertAlmostEqual(c["estimate"],sum(c["windows"]))
        self.assertEqual(len(c["windows"]),6)
        self.assertEqual(values.shape,(6,2,10))
        self.assertTrue(np.all(np.isfinite(values)&(values>=0)))
        answer=await self.client.put(root+"/windows/0",json={"revision":0,"beats":[300],"done":True})
        self.assertEqual(answer.status_code,200)
        self.assertEqual((await self.client.get(root+"/wave-scores")).json(),before)
        self.assertEqual((await self.client.get(root+"/deep-scores")).json(),ensemble)

    async def test_duplicate(self):
        first=await self.upload()
        self.assertEqual(first.status_code,200,first.text)
        with patch("server.analyze",side_effect=AssertionError("recomputed")):
            duplicate=await self.upload()
        self.assertEqual(duplicate.json(),{"id":first.json()["id"],"reused":True})
        self.assertEqual(len((await self.client.get("/api/records")).json()),1)

    @unittest.skipUnless(all((DATA/f"105.{ext}").is_file() for ext in ("hea","dat")), "Needs sample files")
    async def test_import_public_files_without_annotations(self):
        files={key:(name,(DATA/name).read_bytes()) for key,name in
               (("header","105.hea"),("wave","105.dat"))}
        with patch("wfdb.rdann",side_effect=AssertionError("Read reference labels")):
            uploaded=await self.client.post("/api/import",files=files)
        self.assertEqual(uploaded.status_code,200,uploaded.text)
        self.assertFalse(uploaded.json()["reused"])
        rid=uploaded.json()["id"]
        meta=(await self.client.get(f"/api/records/{rid}")).json()
        self.assertEqual((meta["known"],meta["windows"],meta["states"]),("105",180,{}))
        self.assertEqual((await self.client.post("/api/sample")).json(),{"id":rid,"reused":True})

    async def test_save_restart_export(self):
        rid=(await self.upload()).json()["id"]
        root=f"/api/records/{rid}"
        uri=root+"/windows/0"
        self.assertEqual(len((await self.client.get(uri)).content),STEP*4)
        self.assertEqual((await self.client.get(root+"/windows/6")).status_code,404)
        primary=(await self.client.get(root)).json()["segments"][0]["primary"]
        data={"revision":0,"beats":primary[1:],"done":False,"note":"草稿"}
        self.assertEqual((await self.client.put(uri,json=data)).status_code,200)
        self.assertEqual((await self.client.put(uri,json=data)).status_code,409)
        data.update(revision=1,done=True,note="已确认")
        self.assertEqual((await self.client.put(uri,json=data)).status_code,200)
        await self.client.aclose()
        self.client=self.create_client()
        self.assertEqual((await self.client.get("/api/records")).json()[0]["done"],1)
        result=(await self.client.get(root+"/export")).json()
        self.assertEqual(len(result["changes"]),2)
        self.assertEqual(result["states"]["0"]["note"],"已确认")
        self.assertEqual(result["segments"][0]["primary"],primary)
        self.assertNotIn(primary[0],result["current_beats"])

    async def test_invalid_edits(self):
        rid=(await self.upload()).json()["id"]
        uri=f"/api/records/{rid}/windows/0"
        for positions in [[1,1],[STEP],[-1],[9,3],[2.5]]:
            r=await self.client.put(uri,json={"revision":0,"beats":positions,"done":True})
            self.assertEqual(r.status_code,422)
        self.assertEqual((await self.client.get(f"/api/records/{rid}")).json()["states"],{})

