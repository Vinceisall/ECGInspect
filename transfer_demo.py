"""Build an offline, aggregate-only ranking and calibration comparison."""
import csv
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def load(folder):
    with (folder/"records.csv").open(encoding="utf8") as f:
        rows=list(csv.DictReader(f))
    # Keep leading zeros in record IDs. Combine time blocks from each LTDB record.
    result={}
    for row in rows:
        if row["method"] not in ("raw","guarded","fixed","adaptive"):
            continue
        group=result.setdefault(row["record"],{})
        stats=group.setdefault(row["method"],{})
        for name in ("loss_sum","covered","valid","actual","swapped","total"):
            stats[name]=stats.get(name,0)+float(row[name])
    return result


def build():
    folder=ROOT/"transfer"
    data={"st":load(folder),"long":load(folder/"replication")}
    html=(ROOT/"web/transfer.html").read_text(encoding="utf8")
    return html.replace("/*DATA*/null",json.dumps(data).replace("<",r"\u003c"))


if __name__=="__main__":
    (ROOT/"ECGInspect-Transfer.html").write_text(build(),encoding="utf8")
