"""Build a standalone cost-sensitivity dashboard with verified per-cluster comparisons."""
import json
from confirm import require, sha
from transfer_study import read
from cost_model import ROOT, PUB


def payload():
    primary,extra = read(PUB/"summary.json"),read(PUB/"swaps.json")
    for report,lock,csv in [(primary,"prediction-lock.json","records.csv"),(extra,"swap-lock.json","swaps.csv")]:
        require(report["lock"]==sha(PUB/lock) and report["table"]==sha(PUB/csv),"Cost audit mismatch")
    require(extra["primary"]==sha(PUB/"summary.json"),"Swap and main studies differ")
    validation = read(PUB/"validation.json")
    require(sha(ROOT/"cost_validation.py")==validation["source"] and
            all(sha(ROOT/n)==h for n,h in validation["weights"].items()),"Validation mismatch")
    allocation = read(PUB/"allocation.json")
    require(all(allocation[key]==sha(folder) for key,folder in [
        ("source",ROOT/"cost_allocation.py"),("table",PUB/"allocation.csv"),
        ("primary",PUB/"summary.json"),("extra",PUB/"swaps.json")]),"Allocation audit mismatch")
    return dict(allocation=allocation,primary=primary["results"],extra=extra["results"],validation=validation["methods"],
                eligible=primary["decision"]["eligible"])


def build():
    d = json.dumps(payload(),allow_nan=False,separators=(",",":"))
    return (ROOT/"web/cost.html").read_text(encoding="utf8").replace("/*DATA*/null",d)


if __name__=="__main__":
    (ROOT/"ECGInspect-Cost.html").write_bytes(build().encode())
