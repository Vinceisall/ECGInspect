"""Offline study replay. Optional public-dataset excerpts stay local."""
from pathlib import Path
import csv
import json

ROOT = Path(__file__).resolve().parent


def build():
    pub = ROOT/"ood"
    data = {"summary":json.loads((pub/"summary.json").read_bytes())}
    data["follow"] = json.loads((pub/"followup.json").read_bytes())["results"]
    data["locations"] = json.loads((pub/"locations.json").read_bytes())["rows"]
    with (pub/"stress.csv").open(encoding="utf8") as f:
        data["stress"] = list(csv.DictReader(f))
    local = ROOT/"runtime/ood/local-cases.json"
    if local.is_file():
        sample = json.loads(local.read_bytes())
        if sample["lock"] == json.loads((pub/"receipt.json").read_bytes())["lock"]:
            data["examples"] = sample
    html = (ROOT/"web/ood.html").read_text(encoding="utf8")
    return html.replace("/*DATA*/null", json.dumps(data,separators=(",",":")).replace("<",r"\u003c"))


if __name__=="__main__":
    (ROOT/"ECGInspect-OOD.html").write_text(build(),encoding="utf8")
