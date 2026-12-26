"""Deterministic quota allocation on already scored, unconfirmed segments."""
import hashlib
import json
from math import fsum, isfinite

POLICIES = ("fixed", "bounded", "free")
ORDERS = ("score","triples","record")


class InvalidPlan(ValueError):
    pass


def arrange(queue, mode):
    """Within each record, retain descending score order. Never change membership."""
    if mode not in ORDERS:
        raise InvalidPlan("不支持的查看顺序")
    groups = {}
    for item in queue:
        groups.setdefault(item["record_id"],[]).append(item)
    if mode=="record":
        return [item for group in groups.values() for item in group]
    if mode=="triples":
        # Start each block with the highest priority item left anywhere.
        blocks = {}
        for group in groups.values():
            for offset in range(0,len(group),3):
                first = group[offset]
                blocks[first["record_id"],first["index"]] = group[offset:offset+3]
        return [item for x in queue for item in blocks.get((x["record_id"],x["index"]),())]
    return list(queue)


def switches(queue):
    return sum(a["record_id"]!=b["record_id"] for a,b in zip(queue,queue[1:]))


def present(plan, mode):
    original = plan["queue"]
    queue = arrange(original,mode)
    return dict(plan,queue=queue,order=mode,switches=switches(queue),
                score_order_switches=switches(original))


def proportional(capacities, budget):
    """Round proportional quotas while guaranteeing one slot per nonempty row."""
    total = sum(capacities)
    if not capacities or min(capacities) < 1 or not len(capacities) <= budget <= total:
        raise InvalidPlan("总段数须不少于所选记录数，且不能超过未确认片段总数")
    targets = [budget * n for n in capacities]
    slots = [max(1, t // total) for t in targets]
    # Largest shortfall first. When minimum quotas overshoot, remove largest surplus.
    delta = budget - sum(slots)
    direction = 1 if delta > 0 else -1
    for _ in range(abs(delta)):
        eligible = (i for i,n in enumerate(capacities)
                    if (slots[i] < n if direction == 1 else slots[i] > 1))
        best = max(eligible, key=lambda i: (direction * (targets[i] - slots[i]*total), -direction*i))
        slots[best] += direction
    return slots


def allocate(ranked, low, high, budget):
    """Each item is (-score, record_id, window_index). All windows cost one unit."""
    chosen, pool = [], []
    for row, a, b in zip(ranked, low, high, strict=True):
        chosen.extend(row[:a])
        pool.extend(row[a:b])
    chosen.extend(sorted(pool)[:budget-len(chosen)])
    return sorted(chosen)


def compare(records, budget):
    records = sorted(records, key=lambda r:r["id"])
    ids = [r["id"] for r in records]
    if len(set(ids)) != len(ids) or not 2 <= len(ids) <= 48:
        raise InvalidPlan("请选择 2 至 48 条不同记录")
    if len({r["model"] for r in records}) != 1:
        raise InvalidPlan("不能混排不同模型版本的分数，请选用同一模型的记录")
    ranked = []
    for r in records:
        items = [(-s["score"],r["id"],s["index"]) for s in r["segments"]
                 if not r["states"].get(s["index"],{}).get("done")]
        if not items:
            raise InvalidPlan("所选记录中有全部确认的记录，请刷新后重选")
        if any(not isfinite(x[0]) for x in items):
            raise InvalidPlan("存在无效分数")
        ranked.append(sorted(items))
    sizes = list(map(len,ranked))
    fixed = proportional(sizes,budget)
    floors = [max(1, n//2) for n in fixed]
    caps = [min(n,2*k) for n,k in zip(sizes,fixed)]
    rows = [dict(id=r["id"],name=r["name"],known=r["known"],remaining=n,low=a,high=b)
            for r,n,a,b in zip(records,sizes,floors,caps)]
    summary, queues = {}, {}
    for policy, lower, upper in (("fixed",fixed,fixed), ("bounded",floors,caps),
                                 ("free",[0]*len(ids),sizes)):
        chosen = allocate(ranked,lower,upper,budget)
        counts = dict.fromkeys(ids,0)
        for _,rid,_ in chosen:
            counts[rid] += 1
        for row in rows:
            row[policy] = counts[row["id"]]
        summary[policy] = dict(score=fsum(-s for s,_,_ in chosen),
                               unassigned=sum(n==0 for n in counts.values()))
        queues[policy] = [dict(record_id=rid,index=i,score=-s) for s,rid,i in chosen]
    result = dict(format="ECGInspect.schedule.v1",model=records[0]["model"],
                  budget=budget,rows=rows,summary=summary)
    content = json.dumps([result,ranked],separators=(",",":"),allow_nan=False).encode()
    result["token"] = hashlib.sha256(content).hexdigest()
    return result, queues

