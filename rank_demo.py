"""Build the no-network two-stage budget explorer from verified aggregates."""
import json
from rank_model import PUB
from confirm import sha, require
from transfer_study import read


def build():
    stages = []
    for folder in (PUB,PUB/"later"):
        report = read(folder/"summary.json")
        require(report["lock"]==sha(folder/"prediction-lock.json") and
                report["table"]==sha(folder/"records.csv"),"Ranking audit mismatch")
        results = report["results"]
        if folder==PUB:
            overlap = read(PUB/"overlap.json")
            require(overlap["table"]==report["table"],"Cross-source mismatch")
            results.update(overlap["results"])
        stages.append({k:results[k] for k in ("linked","edb","st","excluded")})
    examples = read(PUB/"examples.json")
    require(examples["source"]==sha(PUB.parent/"rank_cases.py"),"Example source mismatch")
    for p,folder in zip(examples["stages"],(PUB,PUB/"later"),strict=True):
        require(p["table"]==sha(folder/"records.csv"),"Examples out of date")
    data = json.dumps(stages,allow_nan=False,separators=(",",":"))
    return (PUB.parent/"web/ranking.html").read_text(encoding="utf8").replace("/*DATA*/null",data).replace(
        "/*CASES*/null",json.dumps(examples["stages"],separators=(",",":")))


if __name__=="__main__":
    (PUB.parent/"ECGInspect-Ranking.html").write_bytes(build().encode())
