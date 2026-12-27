"""Aggregate the frozen gradient logs and replay paired comparisons without torch."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parent
PUB = ROOT/"robust"
ARMS = ("joint","project","pair","both")


def load(path):
    return json.loads(path.read_bytes())


def gradients():
    stats = {}
    for arm in ARMS:
        logs = [load(p) for p in sorted(PUB.glob(f"log-{arm}-*.json"))]
        if len(logs)!=3:
            raise ValueError("Missing seed")
        batches = {}
        for index in range(9):
            epochs = [e for v in logs for e in v["epochs"] if not index or e["epoch"]==index]
            out = []
            for i in range(5):
                layer = [e["layers"][i] for e in epochs]
                numbers = {k:sum(r[k] for r in layer) for k in ("n","negative","residual")}
                means = {k:sum(r[k] for r in layer)/len(layer) for k in ("removed","cosine","norm_ratio")}
                out.append(dict(**numbers,**means))
            batches[index] = out
        stats[arm] = batches
    return stats


def build():
    report = load(PUB/"summary.json")
    if hashlib.sha256((PUB/"prediction-lock.json").read_bytes()).hexdigest()!=report["lock"]:
        raise ValueError("Run mismatch")
    data = dict(isolation=load(PUB/"isolation.json"),normalized=load(PUB/"distance.json")["results"],results=report["results"],grad=gradients())
    local = ROOT/"runtime/robust/cases.json"
    if local.exists():
        payload = load(local)
        if payload["lock"]==report["lock"]:
            data["cases"] = payload["cases"]
    html = (ROOT/"web/robust.html").read_text(encoding="utf8")
    return html.replace("/*DATA*/null",json.dumps(data,separators=(",",":")).replace("<",r"\u003c"))


if __name__=="__main__":
    (ROOT/"ECGInspect-Robust.html").write_text(build(),encoding="utf8")
