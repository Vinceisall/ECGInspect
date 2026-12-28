import csv
import tempfile
import unittest
from pathlib import Path

import httpx
import numpy as np

from closing_study import summary, PUB, ROOT, read, sha
from joint_planner import joint, protected_floor, LIMIT
from closing_demo import build
from server import make_app
from storage import Library


class FinalCheck(unittest.TestCase):
    def test_bound(self):
        self.assertEqual(protected_floor([1,.4,.03,.01],1,4),2)
        self.assertEqual(protected_floor([1,.3,.2,.1],1,4),4)
        self.assertEqual(protected_floor([0,0,0,0],2,4),2)

    def test_invariants(self):
        rng = np.random.default_rng(99)
        records = [dict(id=i,name=str(i),known=None,model="legacy",states={0:dict(done=True)},
                        segments=[dict(index=j) for j in range(n)]) for i,n in enumerate((5,11,9,22))]
        for k in range(4,44):
            scores = {r["id"]:rng.uniform(0,.08,len(r["segments"])) for r in records}
            plan,q = joint(records,k,scores)
            self.assertEqual(len(q["protected"]),k)
            self.assertTrue(all(s["index"]!=0 for s in q["protected"]))
            self.assertTrue(all(r["low"]<=r["protected_low"]<=r["protected"]<=r["high"] and
                                r["donated_score"]<=LIMIT for r in plan["rows"]))
            self.assertGreaterEqual(plan["summary"]["protected"]["score"]+1e-9,plan["summary"]["fixed"]["score"])

    def test_recompute(self):
        report = read(PUB/"results.json")
        lock = read(PUB/"lock.json")
        self.assertEqual(sha(PUB/"lock.json"),report["lock"])
        self.assertEqual(sha(PUB/"records.csv"),report["table"])
        self.assertNotIn("/*DATA*/null",build())
        for n,h in lock["stamp"]["scoring"].items():
            self.assertEqual(sha(ROOT/n),h)
        with (PUB/"records.csv").open(encoding="utf8") as f:
            rows = list(csv.DictReader(f))
        for db in ("af","st"):
            study = [r for r in rows if r["db"]==db]
            for n,h in lock["stamp"]["inputs"][db]["sources"].items():
                self.assertEqual(sha(ROOT/n),h,n)
            self.assertEqual(summary(study),report["results"][db])
            for r in study:
                q = lock["queues"][db][r["record"]]
                self.assertLessEqual(q["loss"],LIMIT)
                self.assertEqual(q["batch"],int(r["batch"]))
                order = sorted(("fixed","bounded","protected"),key=lambda k:len(q[k]))
                for a,b in zip(order,order[1:]):
                    self.assertEqual(q[a],q[b][:len(q[a])])
                    self.assertLessEqual(int(r[a]),int(r[b]))
                    if len(q[a])==len(q[b]):
                        self.assertEqual(r[a],r[b])
                for m in ("fixed","bounded","protected"):
                    self.assertEqual(len(set(q[m])),int(r[m+"_n"]))
                    self.assertLessEqual(int(r[m]),int(r["events"]))


class FinalRoute(unittest.IsolatedAsyncioTestCase):
    async def test_preview_save_and_resume(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t)/"db.sqlite3"
            lib = Library(p)
            for i in range(2):
                x = np.random.default_rng(i).normal(size=3600*3).astype("<f4")
                segments = [dict(index=j,primary=[],secondary=[],score=.1) for j in range(3)]
                lib.store(str(i),str(i),dict(segments=segments,windows=3,model="legacy",known=None),x.tobytes())
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=make_app(p)),
                    base_url="http://127.0.0.1:8765",headers={"X-ECGInspect":"studio"}) as c:
                spec = dict(ids=[1,2],budget=4,neural=True)
                path = "/api/schedules"
                preview = (await c.post(path+"/preview",json=spec)).json()
                self.assertIn("protected",preview["summary"])
                request = dict(**spec,policy="protected",token=preview["token"])
                saved = await c.post(path,json=request)
                self.assertEqual(saved.status_code,200,saved.text)
                self.assertEqual((await c.post(path,json=dict(request,neural=False))).status_code,422)
                plan = (await c.get(path+"/1")).json()
                self.assertEqual(len(plan["queue"]),4)
                for r in plan["queue"]:
                    self.assertEqual(r["score"],plan["priorities"][str(r["record_id"])][r["index"]])
                self.assertEqual((await c.get("/results")).status_code,200)
