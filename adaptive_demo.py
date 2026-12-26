"""Generate a portable, offline replay using derived per-window results only."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def render():
    datasets = {}
    for name in ("incart", "svdb", "mitdb"):
        path = ROOT / "adaptive" / name
        raw = (path / "demo.json").read_bytes()
        receipt = json.loads((path / "receipt.json").read_text(encoding="utf8"))
        if hashlib.sha256(raw).hexdigest() != receipt["results"]["demo.json"]:
            raise ValueError("Modified demo data: " + name)
        datasets[name] = json.loads(raw)
    page = (ROOT / "web/adaptive.html").read_text(encoding="utf8")
    script = (ROOT / "web/adaptive.js").read_text(encoding="utf8")
    data = json.dumps(datasets, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    return page.replace("__APP__", script).replace("__DATA__", data)


if __name__ == "__main__":
    (ROOT / "ECGInspect-Adaptive.html").write_text(render(), encoding="utf8")
    print("ECGInspect-Adaptive.html")
