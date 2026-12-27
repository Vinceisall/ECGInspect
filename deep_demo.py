"""Produce an offline review of the crossed-model experiment."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def build():
    folder = ROOT / "deep"
    obj = {"summary": json.loads((folder/"summary.json").read_bytes())}
    obj["audit"] = json.loads((folder/"sensitivity.json").read_bytes())["report"]
    for k in ("blocks", "selections", "misses", "sensitivity"):
        with (folder/(k+".csv")).open(encoding="utf8") as f:
            obj[k] = list(csv.DictReader(f))
    source = (ROOT/"web/deep.html").read_text(encoding="utf8")
    return source.replace("/*DATA*/null", json.dumps(obj, separators=(",", ":")).replace("<", r"\u003c"))


if __name__ == "__main__":
    (ROOT/"ECGInspect-Deep.html").write_text(build(), encoding="utf8")
