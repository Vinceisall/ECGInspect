"""Jointly choose quotas and membership for a fixed portable neural score."""
import hashlib
import json
from math import fsum
import numpy as np
from cost_model import paths, context, scores
from scheduling import InvalidPlan, compare, allocate

LIMIT = .05
MODEL = "ECGInspect.count-1.0"


def priorities(ch,signal):
    return scores(ch,context(signal,len(ch)),paths("count")).mean(0).tolist()


def protected_floor(values,low,fixed,limit=LIMIT):
    """values is nonnegative and descending. Keep the longest allowable suffix loss."""
    q = fixed
    while q>low and fsum(values[q-1:fixed])<=limit:
        q -= 1
    return q


def joint(records,budget,predictions):
    rows = []
    for r in sorted(records,key=lambda v:v["id"]):
        v = predictions[r["id"]]
        if len(v)!=len(r["segments"]) or not np.isfinite(v).all() or min(v)<0:
            raise InvalidPlan("计数网络分数与记录不一致")
        rows.append(dict(r,model=MODEL,segments=[dict(s,score=float(v[s["index"]])) for s in r["segments"]]))
    plan,queues = compare(rows,budget)
    ranked,low,high = [],[],[]
    for r,x in zip(rows,plan["rows"],strict=True):
        items = sorted((-s["score"],r["id"],s["index"]) for s in r["segments"]
                       if not r["states"].get(s["index"],{}).get("done"))
        floor = protected_floor([-s for s,_,_ in items],x["low"],x["fixed"])
        x["protected_low"] = floor
        ranked.append(items)
        low.append(floor)
        high.append(x["high"])
    selected = allocate(ranked,low,high,budget)
    queues["protected"] = [dict(record_id=rid,index=i,score=-s) for s,rid,i in selected]
    for row,items in zip(plan["rows"],ranked,strict=True):
        n = sum(rid==row["id"] for _,rid,_ in selected)
        row["protected"] = n
        row["donated_score"] = fsum(-s for s,_,_ in items[n:row["fixed"]])
    plan["summary"]["protected"] = dict(score=fsum(-s for s,_,_ in selected),unassigned=0)
    plan["limit"] = LIMIT
    plan["token"] = hashlib.sha256(json.dumps(plan,sort_keys=True,allow_nan=False).encode()).hexdigest()
    return plan,queues
