"""Offline paired experiment viewer. Only derived results are distributed."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def build():
    pub = ROOT/"multi"
    report = json.loads((pub/"summary.json").read_bytes())
    ranks = (pub/"ranks.json").read_bytes()
    if hashlib.sha256(ranks).hexdigest()!=report["outputs"]["ranks.json"]:
        raise ValueError("Ranks do not match evaluation")
    data = dict(transitions=json.loads((pub/"transitions.json").read_bytes())["results"]["totals"],
                results=report["results"],rows=json.loads(ranks))
    local = ROOT/"runtime/multi/cases.json"
    if local.is_file():
        saved = json.loads(local.read_bytes())
        if saved["lock"]==report["lock"]:
            data["cases"] = saved["cases"]
    html = (ROOT/"web/multi.html").read_text(encoding="utf8")
    return html.replace("/*DATA*/null",json.dumps(data,separators=(",",":")).replace("<",r"\u003c"))


if __name__=="__main__":
    (ROOT/"ECGInspect-Multi.html").write_text(build(),encoding="utf8")
