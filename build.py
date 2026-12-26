"""Build a self-contained review workbench from development predictions."""
import argparse
import base64
import csv
import json
from collections import defaultdict

import numpy as np
from prepare import ROOT, SPLIT, CACHE, FS, STEP, N
from study import RESULTS


def table(name):
    with (RESULTS / (name+".csv")).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def package(ids):
    rows = table("r2_windows")
    metrics = table("r2_metrics")
    policy = defaultdict(dict)
    predictions = defaultdict(list)
    for row in table("batch_predictions"):
        predictions[row["record"]].append(row)
    for row in table("batch_records"):
        if row["method"] != "fusion":
            continue
        info = policy[row["record"]]
        info.update(batch=int(row["batch"]), errors=int(row["fn"])+int(row["fp"]))
        info[row["policy"]] = dict(queue=[int(t)//10 for t in row["starts_s"].split()],
                                   covered=int(row["covered_fn"])+int(row["covered_fp"]))
    for rid, item in policy.items():
        ordered = sorted(predictions[rid], key=lambda r:(-float(r["fusion"]),float(r["tie"])))
        item["order"] = [int(r["start_s"])//10 for r in ordered]
        if sorted(item["order"]) != list(range(N)):
            raise ValueError(f"Missing batch predictions for {rid}")
        for key in ("fixed","bounded","free"):
            q = item[key]["queue"]
            if q != item["order"][:len(q)]:
                raise ValueError(f"Stale batch queue: {rid} / {key}")
    if set(policy) != set(SPLIT["dev"]):
        raise ValueError("Batch records and split do not match")
    records = {}
    for rid in ids:
        score = [r for r in rows if r["record"] == rid]
        if [int(r["start_s"]) for r in score] != list(range(0,1800,10)):
            raise ValueError(f"Missing predictions for {rid}")
        with np.load(CACHE / f"{rid}.npz") as z:
            scaled = np.rint(z["signal"] * 1000)
            if np.abs(scaled).max() > 32767:
                raise ValueError("Amplitude exceeds export range")
            record = {
                "signal": base64.b64encode(scaled.astype("<i2").tobytes()).decode("ascii"),
                "lead": str(z["lead"]), "p": z["primary"].tolist(), "q": z["secondary"].tolist(),
                "ref": z["ref"].tolist(),
                "batchScore": [float(r["fusion"]) for r in sorted(predictions[rid],
                                                              key=lambda r:int(r["start_s"]))],
                "scores": {k:[float(r[k]) for r in score] for k in
                           ["fusion","rr","disagreement","ratio","direction","extended",
                            "ratio_local","x_only","g_only"]}}
            records[rid] = record
    totals = [r for r in table("batch_rounds") if r["seed"]=="20261225" and r["method"]=="fusion"]
    return dict(fs=FS, step=STEP, windows=N, records=records, metrics=metrics,
                policy=policy,totals=totals)


def app_page(payload, *, batch_start=False):
    template = (ROOT/"web"/"index.html").read_text(encoding="utf-8")
    if batch_start:
        template = (template.replace("<body>", '<body data-start="batch">')
                    .replace("· 心搏复核工作台</title>", "· 批量调度实验</title>")
                    .replace('<div id="batchView" hidden>', '<div id="batchView">')
                    .replace('<div id="singleView">', '<div id="singleView" hidden>'))
    app = "\n".join((ROOT/"web"/name).read_text(encoding="utf-8")
                    for name in ("review.js","batch.js"))
    return template.replace("/*SCRIPT*/", app).replace("/*DATA*/", payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sizes = parser.add_mutually_exclusive_group()
    sizes.add_argument("--all", action="store_true", help="Include all 28 development records (default)")
    sizes.add_argument("--lite", action="store_true", help="Only include four waveforms")
    ids = ["105", "108", "203", "208"] if parser.parse_args().lite else SPLIT["dev"]
    payload = json.dumps(package(ids), separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    for name, batch_start in [("ECGInspect.html", False), ("ECGInspect-Batch.html", True)]:
        (ROOT/name).write_text(app_page(payload, batch_start=batch_start), encoding="utf-8")
