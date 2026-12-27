"""Build a local comparison page from the published aggregates only."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def build():
    data = {}
    for key in ("internal", "first", "next"):
        src = ROOT/"calibration"
        data[key] = {"summary": json.loads((src/(key+".json")).read_text(encoding="utf8"))}
        for suffix in ("records", "bins"):
            with (src/f"{key}-{suffix}.csv").open(encoding="utf8") as f:
                data[key][suffix] = list(csv.DictReader(f))
    audit = src/"sensitivity"
    data["audit"] = {"summary": json.loads((audit/"summary.json").read_text())["10"]["0"]}
    data["later"] = {"summary": json.loads((src/"later/results.json").read_text())["supported"]}
    for suffix in ("records", "bins"):
        with (audit/f"{suffix}.csv").open(encoding="utf8") as f:
            data["audit"][suffix] = [r for r in csv.DictReader(f) if r["block"]=="0"]
        with (src/"later"/f"supported-{suffix}.csv").open(encoding="utf8") as f:
            data["later"][suffix] = list(csv.DictReader(f))
    template = (ROOT/"web/calibration.html").read_text(encoding="utf8")
    return template.replace("/*DATA*/null", json.dumps(data, ensure_ascii=True).replace("<", r"\u003c"))


if __name__ == "__main__":
    out = ROOT/"ECGInspect-Calibration.html"
    out.write_text(build(), encoding="utf8")
    print(out.name)

