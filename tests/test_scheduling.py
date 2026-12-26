import itertools
import tempfile
import unittest
from pathlib import Path

import httpx
import numpy as np

from batch import select
from prepare import STEP
from scheduling import arrange, compare, InvalidPlan, ORDERS, POLICIES, proportional, switches
from queue_study import study
from server import make_app
from storage import Library


def row(rid, scores, model="m"):
    return dict(id=rid,name=str(rid),known=None,model=model,states={},
                segments=[dict(index=i,score=float(s)) for i,s in enumerate(scores)])


class Allocator(unittest.TestCase):
    def test_presentation_keeps_membership_and_within_record_order(self):
        queue=[dict(record_id=rid,index=i) for i,rid in enumerate([1,2,1,3,2,1,2,1,2])]
        original=[dict(item) for item in queue]
        for mode in ORDERS:
            seq=arrange(queue,mode)
            self.assertCountEqual(seq,queue)
            for rid in (1,2,3):
                self.assertEqual([x for x in seq if x["record_id"]==rid],
                                 [x for x in original if x["record_id"]==rid])
        self.assertEqual(switches(arrange(queue,"record")),2)
        self.assertEqual([x["index"] for x in arrange(queue,"triples")],[0,2,5,1,4,6,3,7,8])
        self.assertEqual(queue,original)

    def test_replay_development_batches(self):
        details,totals=study()
        self.assertEqual(len(details),45)
        for policy,n in zip(POLICIES,[578,812,879]):
            for row in totals:
                if row["policy"]==policy:
                    self.assertEqual((row["selected"],row["first_quarter"],row["covered"]),(504,127,n))
        bounded=[r for r in totals if r["policy"]=="bounded"]
        self.assertEqual([r["switches"] for r in bounded],[219,96,23])
        self.assertEqual([r["early_covered"] for r in bounded],[496,488,282])

    def test_matches_equal_duration_experiment(self):
        scores=np.random.default_rng(112).random((5,180))
        data=[row(i+1,s) for i,s in enumerate(scores)]
        result,queues=compare(data,90)
        for item in result["rows"]:
            self.assertEqual((item["fixed"],item["low"],item["high"]),(18,9,36))
        for policy in POLICIES:
            mask=select(scores,np.zeros_like(scores),policy)
            chosen={(i["record_id"]-1,i["index"]) for i in queues[policy]}
            self.assertEqual(chosen,set(zip(*np.where(mask))))

    def test_minimum_and_uneven_rounding(self):
        self.assertEqual(proportional([1,1,1,1,180],6),[1,1,1,1,2])
        self.assertEqual(proportional([3,5,12],10),[2,2,6])
        self.assertEqual(proportional([4,15,13],32),[4,15,13])
        for sizes in itertools.product(range(1,6),repeat=3):
            for b in range(3,sum(sizes)+1):
                q=proportional(sizes,b)
                self.assertEqual(sum(q),b)
                self.assertTrue(all(1<=v<=n for n,v in zip(sizes,q)))

    def test_exhaustive_small_optima(self):
        data=[row(1,[6,2,3,5]),row(2,[2,4]),row(3,[8,9,7])]
        scores=[(r["id"],s["score"]) for r in data for s in r["segments"]]
        for budget in range(3,10):
            plan,queues=compare(data,budget)
            for policy in POLICIES:
                def feasible(subset):
                    for r in plan["rows"]:
                        n=sum(i==r["id"] for i,_ in subset)
                        if policy=="fixed" and n!=r["fixed"]: return False
                        if policy=="bounded" and not r["low"]<=n<=r["high"]: return False
                    return True
                best=max(sum(s for _,s in subset) for subset in itertools.combinations(scores,budget)
                         if feasible(subset))
                self.assertEqual(best,plan["summary"][policy]["score"])
                self.assertEqual(len(queues[policy]),budget)
                self.assertEqual(len({(x["record_id"],x["index"]) for x in queues[policy]}),budget)

    def test_confirmed_excluded_draft_retained_stable_ties(self):
        a,b=row(1,[30,8,8]),row(2,[2,2,2])
        a["states"]={0:{"done":True},1:{"done":False}}
        result,queues=compare([a,b],2)
        self.assertEqual((result,queues),compare([b,a],2))
        self.assertEqual([v["index"] for v in queues["free"]],[1,2])
        self.assertEqual(result["summary"]["free"]["unassigned"],1)
        self.assertEqual(result["summary"]["bounded"]["unassigned"],0)

    def test_reject_invalid_or_mixed(self):
        a,b=row(1,[1,2]),row(2,[3,4])
        for rows,n in [([a,b],1),([a,b],5),([a,a],2),([a],2),([a,row(2,[])],2),
                       ([a,row(2,[3],"other")],2),([a,row(2,[float("nan")])],2)]:
            with self.assertRaises(InvalidPlan):
                compare(rows,n)


class ScheduleRoutes(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.db=Path(self.temp.name)/"test.sqlite3"
        lib=Library(self.db)
        for idx,values in enumerate(([9,8,3],[7,6,2,5,4,1]),1):
            meta=row(idx,values)
            for key in ("id","name","states"):
                del meta[key]
            lib.store(str(idx),str(idx),dict(**meta,windows=len(values)),bytes(len(values)*STEP*4))
        self.client=self.connect()
        self.spec={"ids":[1,2],"budget":3}
        self.path="/api/schedules"

    def connect(self):
        return httpx.AsyncClient(transport=httpx.ASGITransport(app=make_app(self.db)),
                                 base_url="http://127.0.0.1:8765",headers={"X-ECGInspect":"studio"})

    async def asyncTearDown(self):
        await self.client.aclose()
        self.temp.cleanup()

    async def proposal(self):
        preview=await self.client.post(self.path+"/preview",json=self.spec)
        self.assertEqual(preview.status_code,200,preview.text)
        return dict(**self.spec,token=preview.json()["token"],policy="bounded")

    async def test_reopen_export_and_reuse(self):
        proposal=await self.proposal()
        self.assertEqual((await self.client.get(self.path)).json(),[])
        for _ in range(2):
            self.assertEqual((await self.client.post(self.path,json=proposal)).json(),{"id":1})
        saved=(await self.client.get(self.path+"/1")).json()
        self.assertEqual(saved["done"],0)
        self.assertEqual([x["score"] for x in saved["queue"]],[9,8,7])
        uri="/api/records/1/windows/0"
        edit=dict(revision=0,beats=[],done=True,note="private")
        self.assertEqual((await self.client.put(uri,json=edit)).status_code,200)
        await self.client.aclose()
        self.client=self.connect()
        self.assertEqual((await self.client.get(self.path)).json()[0]["done"],1)
        result=await self.client.get(self.path+"/1/export")
        for mode in ORDERS:
            changed=(await self.client.get(self.path+"/1/export?order="+mode)).json()
            self.assertEqual(changed["order"],mode)
            self.assertCountEqual(changed["queue"],result.json()["queue"])
        self.assertEqual((await self.client.get(self.path+"/1?order=unknown")).status_code,422)
        self.assertNotIn("private",result.text)
        self.assertTrue(result.json()["queue"][0]["done"])
        self.assertEqual(result.json()["token"],saved["token"])
        await self.client.put(uri,json=dict(edit,revision=1,done=False))
        restored=(await self.client.get(self.path+"/1")).json()
        self.assertEqual(restored["done"],0)
        self.assertTrue(restored["queue"][0]["draft"])

    async def test_stale_preview_and_bad_requests(self):
        proposal=await self.proposal()
        await self.client.put("/api/records/1/windows/0",json=dict(revision=0,beats=[],done=True))
        self.assertEqual((await self.client.post(self.path,json=proposal)).status_code,422)
        for invalid in [dict(policy="fake"),dict(ids=[1,1]),dict(budget=2.1),dict(ids=[1,True])]:
            self.assertEqual((await self.client.post(self.path,json=dict(proposal,**invalid))).status_code,422)
        self.assertEqual((await self.client.get(self.path+"/9")).status_code,404)
        self.assertEqual((await self.client.get(self.path)).json(),[])
        self.assertEqual((await self.client.post("/api/sample/102")).status_code,404)

