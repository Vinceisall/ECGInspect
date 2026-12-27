"""Build the offline uncertainty audit from aggregate tables."""
import csv
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def build():
    folder=ROOT/"risk"
    data={"summary":json.loads((folder/"summary.json").read_text(encoding="utf8"))}
    for key in ("changes","intervals","blocks"):
        with (folder/(key+".csv")).open(encoding="utf8") as f:
            data[key]=list(csv.DictReader(f))
    html=(ROOT/"web/risk.html").read_text(encoding="utf8")
    return html.replace("/*DATA*/null",json.dumps(data, separators=(",",":")).replace("<",r"\u003c"))


if __name__=="__main__":
    (ROOT/"ECGInspect-Risk.html").write_text(build(),encoding="utf8")
