"""Post-hoc workflow study: record changes and early coverage on fixed held-out queues."""
import csv
from collections import defaultdict
from math import ceil

from prepare import SPLIT
from scheduling import compare, arrange, switches, POLICIES, ORDERS
from study import RESULTS, csv_out


def read(name):
    with (RESULTS/name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def replay():
    groups = defaultdict(dict)
    for row in read("batch_predictions.csv"):
        rid = int(row["record"])
        batch = int(row["batch"])
        group = groups[batch]
        item = group.setdefault(rid,dict(id=rid,name=str(rid),model=f"heldout-{batch}",
                                         known=str(rid),segments=[],states={}))
        item["segments"].append(dict(index=int(row["start_s"])//10,score=float(row["fusion"])))
    if len(groups)!=5 or sorted(str(i) for g in groups.values() for i in g)!=sorted(SPLIT["dev"]):
        raise ValueError("Development set mismatch")
    # Compare generated queues to previously published selections before scoring.
    published = {(int(r["batch"]),r["policy"],int(r["record"])):r
                 for r in read("batch_records.csv") if r["method"]=="fusion"}
    plans = []
    for batch,records in sorted(groups.items()):
        _,queues = compare(records.values(),18*len(records))
        for policy,queue in queues.items():
            for rid in records:
                expected = published[batch,policy,rid]["starts_s"].split()
                actual = [str(x["index"]*10) for x in queue if x["record_id"]==rid]
                if expected!=actual:
                    raise ValueError(f"Replayed selections differ for {batch}, {rid}, {policy}")
            plans.append((batch,policy,queue))
    return plans


def study():
    plans = replay()
    errors = {(int(row["record"]),int(row["start_s"])//10):int(row["fn"])+int(row["fp"])
              for row in read("dev_windows.csv")}
    details = []
    for batch,policy,queue in plans:
        for mode in ORDERS:
            seq = arrange(queue,mode)
            counts = [errors[item["record_id"],item["index"]] for item in seq]
            details.append(dict(batch=batch,policy=policy,order=mode,selected=len(seq),
                switches=switches(seq),first_quarter=ceil(len(seq)/4),
                early_covered=sum(counts[:ceil(len(seq)/4)]),covered=sum(counts)))
    totals = []
    for policy in POLICIES:
        for mode in ORDERS:
            rows = [r for r in details if r["policy"]==policy and r["order"]==mode]
            total = {key:sum(r[key] for r in rows)
                     for key in ("selected","switches","first_quarter","early_covered","covered")}
            totals.append(dict(policy=policy,order=mode,**total))
    return details,totals


if __name__=="__main__":
    details,totals=study()
    csv_out("queue_batches.csv",details)
    csv_out("queue_order.csv",totals)
    for row in totals:
        print(*row.values())

