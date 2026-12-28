"""Render the final comparison without patient waveforms, labels or working database."""
import csv
import json
from pathlib import Path
from confirm import sha, require

ROOT = Path(__file__).resolve().parent
PUB = ROOT/"closing"


def build():
    d = json.loads((PUB/"results.json").read_bytes())
    require(sha(PUB/"records.csv")==d["table"] and sha(PUB/"lock.json")==d["lock"],"Closing audit mismatch")
    with (PUB/"records.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    data = json.dumps(dict(results=d["results"],rows=rows),separators=(",",":"),allow_nan=False)
    return (ROOT/"web/results.html").read_text(encoding="utf8").replace("/*DATA*/null",data)


if __name__=="__main__":
    (ROOT/"ECGInspect-Results.html").write_bytes(build().encode())
