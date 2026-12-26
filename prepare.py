"""Fetch verified MIT-BIH files and produce offline features. Default: development only."""
import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA, CACHE = ROOT / "data", ROOT / "cache"
SPLIT = json.loads((ROOT / "split.json").read_text())
DIGEST = {f: h for h, f in (line.split() for line in (ROOT / "checksums.txt").read_text().splitlines())}
FEATURES = ["disagreement", "disagreement_ratio", "rr_max", "rr_spread", "rr_short",
            "rr_long", "beat_count", "amplitude", "roughness", "drift", "morphology"]
BEATS = set("NLRBAaJSVrFejnE/fQ")
N = 180
FS = 360
STEP = 10 * FS
TOL = 54
DEMO_IDS = ("104", "105", "108")


def subject(rid):
    return "201" if rid == "202" else rid


def check_split():
    dev, test = [SPLIT[k] for k in ("dev", "test")]
    if (set(map(subject, dev)) & set(map(subject, test)) or
            not set(SPLIT["pilot"]) <= set(dev) or len(dev + test) != 48 or
            set(dev + test) != {f[:3] for f in DIGEST}):
        raise ValueError("Invalid or overlapping subject partition")


def verified(filename):
    path = DATA / filename
    if not path.exists():
        url = "https://physionet.org/files/mitdb/1.0.0/" + filename
        with urlopen(url, timeout=90) as response:
            content = response.read()
    else:
        content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != DIGEST[filename]:
        raise ValueError(f"SHA-256 mismatch: {filename}")
    if not path.exists():
        path.write_bytes(content)


def unmatched(a, b, tolerance=TOL):
    """Chronological maximum-cardinality matching with an inclusive tolerance."""
    i = j = 0
    left, right = [], []
    while i < len(a) and j < len(b):
        if a[i] < b[j] - tolerance:
            left.append(a[i])
            i += 1
        elif b[j] < a[i] - tolerance:
            right.append(b[j])
            j += 1
        else:
            i += 1
            j += 1
    return np.asarray(left + list(a[i:]), dtype=int), np.asarray(right + list(b[j:]), dtype=int)


def count(events, windows=N):
    return np.bincount(np.asarray(events, dtype=int) // STEP, minlength=windows)[:windows]


def features(x, primary, secondary, windows=N):
    """Offline, full-record statistics. No reference labels are accepted here."""
    a, b = unmatched(primary, secondary)
    d = count(np.r_[a, b], windows)
    p_count = count(primary, windows)
    disagreement_ratio = d / np.maximum(p_count + count(secondary, windows), 1)
    groups = x[:windows * STEP].reshape(windows, STEP)
    scale = max(np.std(x), 1e-6)
    amp = np.ptp(groups, axis=1) / scale
    rough = np.std(np.diff(groups, axis=1), axis=1) / scale
    drift = np.ptp(groups.reshape(windows, 20, STEP // 20).mean(axis=2), axis=1) / scale
    rr = np.diff(primary)
    median = float(np.median(rr)) if len(rr) else FS
    rr_ids = primary[1:] // STEP
    metrics = np.zeros((windows, 4))
    for i in range(windows):
        r = rr[rr_ids == i]
        if len(r):
            metrics[i] = np.array([np.max(abs(r - median)), np.std(r), min(r), max(r)]) / FS
    # Template distance from aligned 200 ms beat snippets.
    valid = primary[(primary >= 36) & (primary + 36 < len(x)) & (primary < (windows+1)*STEP)]
    morphology = np.zeros(windows + 1)
    if len(valid):
        snippets = x[valid[:, None] + np.arange(-36, 37)]
        snippets = snippets - snippets.mean(axis=1, keepdims=True)
        snippets /= np.maximum(np.linalg.norm(snippets, axis=1, keepdims=True), 1e-8)
        template = np.median(snippets, axis=0)
        template /= max(np.linalg.norm(template), 1e-8)
        np.maximum.at(morphology, valid // STEP, 1 - snippets @ template)
    return np.column_stack([d, disagreement_ratio, metrics, p_count, amp, rough,
                            drift, morphology[:windows]])


def prepare(rid):
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mpl"))
    import pandas as pd
    pd.options.future.infer_string = False  # WFDB 4.3.0 annotation table
    import wfdb
    from wfdb import processing
    for ext in ("hea", "dat", "atr"):
        verified(f"{rid}.{ext}")
    path = str(DATA / rid)
    rec = wfdb.rdrecord(path, channels=[0])
    x = rec.p_signal[:, 0]
    if rec.fs != FS or not N * STEP <= len(x) < (N + 1) * STEP or not np.isfinite(x).all():
        raise ValueError(f"Unexpected signal format: {rid}")
    p = processing.xqrs_detect(x, FS, verbose=False)
    q = processing.gqrs_detect(sig=x, fs=FS)
    X = features(x, p, q)
    ann = wfdb.rdann(path, "atr")
    ref = np.array([s for s, label in zip(ann.sample, ann.symbol) if label in BEATS], dtype=int)
    fn, fp = unmatched(ref, p)
    np.savez(CACHE / f"{rid}.npz", features=X, fn=count(fn), fp=count(fp), ref=ref,
             primary=p, secondary=q, signal=x, lead=rec.sig_name[0])
    return rid


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--partition", choices=["pilot", "dev", "test"], default="dev")
    source.add_argument("--sample-only", action="store_true", help="Fetch only 105.hea and 105.dat for the local app")
    source.add_argument("--batch-samples", action="store_true", help="Fetch three development signal pairs for scheduling")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    check_split()
    DATA.mkdir(exist_ok=True)
    if args.sample_only or args.batch_samples:
        for rid in DEMO_IDS if args.batch_samples else ("105",):
            for filename in (rid+".hea",rid+".dat"):
                verified(filename)
                print("Verified", filename)
        raise SystemExit(0)
    CACHE.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for record_id in pool.map(prepare, SPLIT[args.partition]):
            print("Prepared", record_id, flush=True)
