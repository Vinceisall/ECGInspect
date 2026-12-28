"""SQLite storage for reviewed signals. Each save appends an immutable revision."""
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from prepare import STEP
from scheduling import compare, InvalidPlan


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Conflict(Exception):
    pass


class Missing(Exception):
    pass


class Library:
    def __init__(self, filename):
        self.file = Path(filename)
        self.file.parent.mkdir(exist_ok=True,parents=True)
        with self.db() as con:
            con.executescript("""
                CREATE TABLE IF NOT EXISTS records (
                  id INTEGER PRIMARY KEY,
                  digest TEXT UNIQUE NOT NULL, name TEXT NOT NULL, created TEXT NOT NULL,
                  metadata TEXT NOT NULL, waveform BLOB NOT NULL);
                CREATE TABLE IF NOT EXISTS revisions (
                  record_id INTEGER NOT NULL REFERENCES records(id), segment INTEGER NOT NULL,
                  revision INTEGER NOT NULL, edited TEXT NOT NULL, snapshot TEXT NOT NULL,
                  PRIMARY KEY(record_id, segment, revision));
                CREATE TABLE IF NOT EXISTS schedules (
                  id INTEGER PRIMARY KEY, token TEXT NOT NULL, policy TEXT NOT NULL,
                  created TEXT NOT NULL, plan TEXT NOT NULL, UNIQUE(token,policy));
            """)

    @contextmanager
    def db(self):
        con = sqlite3.connect(self.file,timeout=10)
        con.row_factory=sqlite3.Row
        con.execute("PRAGMA foreign_keys=ON")
        try:
            with con:
                yield con
        finally:
            con.close()

    def lookup(self,digest):
        with self.db() as con:
            row=con.execute("SELECT id FROM records WHERE digest=?",(digest,)).fetchone()
            return row["id"] if row else None

    def store(self,digest,name,metadata,waveform):
        with self.db() as con:
            con.execute("""INSERT OR IGNORE INTO records(digest,name,created,metadata,waveform)
                           VALUES (?,?,?,?,?)""",
                        (digest,name,stamp(),json.dumps(metadata,allow_nan=False),waveform))
            return con.execute("SELECT id FROM records WHERE digest=?",(digest,)).fetchone()[0]

    @staticmethod
    def snapshots(con,rid):
        records = con.execute("""SELECT r.* FROM revisions r JOIN
           (SELECT segment, MAX(revision) rev FROM revisions WHERE record_id=? GROUP BY segment) last
           ON last.segment=r.segment AND last.rev=r.revision WHERE record_id=?""",(rid,rid))
        return {row["segment"]:dict(**json.loads(row["snapshot"]),revision=row["revision"],
                                     edited=row["edited"]) for row in records}

    def records(self):
        with self.db() as con:
            result=[]
            for row in con.execute("SELECT id,name,created,metadata FROM records ORDER BY id DESC"):
                meta=json.loads(row["metadata"])
                meta.pop("segments")
                states=self.snapshots(con,row["id"])
                result.append(dict(id=row["id"],name=row["name"],created=row["created"],
                                   done=sum(v["done"] for v in states.values()),**meta))
            return result

    def record(self,rid,history=False):
        with self.db() as con:
            con.execute("BEGIN")
            row=con.execute("SELECT id,name,created,metadata FROM records WHERE id=?",(rid,)).fetchone()
            if row is None:
                raise Missing()
            info=dict(id=rid,name=row["name"],created=row["created"],**json.loads(row["metadata"]))
            info["states"]=self.snapshots(con,rid)
            if history:
                info["changes"]=[dict(index=r["segment"],revision=r["revision"],edited=r["edited"],
                                      **json.loads(r["snapshot"])) for r in con.execute(
                    "SELECT * FROM revisions WHERE record_id=? ORDER BY rowid",(rid,))]
            return info

    def schedule(self, ids, budget, policy=None, token=None, predictions=None):
        """Preview or commit a snapshot. No waveform or expert label enters the scheduler."""
        with self.db() as con:
            con.execute("BEGIN IMMEDIATE" if policy else "BEGIN")
            records = []
            for rid in ids:
                row = con.execute("SELECT name,metadata FROM records WHERE id=?", (rid,)).fetchone()
                if row is None:
                    raise Missing()
                records.append(dict(id=rid,name=row["name"],states=self.snapshots(con,rid),
                                    **json.loads(row["metadata"])))
            if predictions is not None:
                from joint_planner import joint
                plan,queues = joint(records,budget,predictions)
            else:
                plan,queues = compare(records,budget)
            if policy is not None and policy not in queues:
                raise InvalidPlan("保护分配需要选择计数网络")
            if policy is None:
                return plan
            if token != plan["token"]:
                raise InvalidPlan("待复核片段已变化，请重新计算方案")
            if predictions is not None:
                plan["priorities"] = predictions
            plan.update(policy=policy,queue=queues[policy])
            con.execute("INSERT OR IGNORE INTO schedules(token,policy,created,plan) VALUES(?,?,?,?)",
                        (token,policy,stamp(),json.dumps(plan,allow_nan=False)))
            return {"id":con.execute("SELECT id FROM schedules WHERE token=? AND policy=?",
                                     (token,policy)).fetchone()[0]}

    def schedules(self, sid=None):
        with self.db() as con:
            con.execute("BEGIN")
            query = "SELECT id,created,plan FROM schedules"
            rows = (con.execute(query+" WHERE id=?",(sid,)) if sid is not None else
                    con.execute(query+" ORDER BY id DESC"))
            snapshots, result = {}, []
            for row in rows:
                plan = json.loads(row["plan"])
                plan.update(id=row["id"],created=row["created"])
                for item in plan["queue"]:
                    rid = item["record_id"]
                    if rid not in snapshots:
                        snapshots[rid] = self.snapshots(con,rid)
                    state = snapshots[rid].get(item["index"])
                    item["done"] = bool(state and state["done"])
                    item["draft"] = bool(state and not state["done"])
                plan["done"] = sum(item["done"] for item in plan["queue"])
                if sid is not None:
                    return plan
                plan.pop("queue")
                result.append(plan)
            if sid is not None:
                raise Missing()
            return result

    def signal_input(self,rid):
        """Only immutable automatic marks and the stored signal, never revisions."""
        with self.db() as con:
            row=con.execute("SELECT metadata,waveform FROM records WHERE id=?",(rid,)).fetchone()
            if row is None:
                raise Missing()
            return json.loads(row["metadata"])["segments"],row["waveform"]

    def window(self,rid,index):
        with self.db() as con:
            row=con.execute("SELECT substr(waveform,?,?) FROM records WHERE id=?",
                            (index*STEP*4+1,STEP*4,rid)).fetchone()
            if not row or index<0 or len(row[0])!=STEP*4:
                raise Missing()
            return row[0]

    def save(self,rid,index,revision,beats,done,note):
        if beats!=sorted(set(beats)) or any(b//STEP!=index for b in beats):
            raise ValueError("标记必须在当前片段内且按时间顺序排列，不可重复")
        with self.db() as con:
            con.execute("BEGIN IMMEDIATE")
            row=con.execute("SELECT length(waveform) FROM records WHERE id=?",(rid,)).fetchone()
            if not row or not 0<=index<row[0]//(4*STEP):
                raise Missing()
            last=con.execute("""SELECT COALESCE(MAX(revision),0) FROM revisions
                             WHERE record_id=? AND segment=?""",(rid,index)).fetchone()[0]
            if last!=revision:
                raise Conflict()
            data=dict(beats=beats,done=done,note=note.strip())
            edited=stamp()
            con.execute("INSERT INTO revisions VALUES(?,?,?,?,?)",
                        (rid,index,revision+1,edited,json.dumps(data,ensure_ascii=False)))
            return dict(**data,revision=revision+1,edited=edited)
