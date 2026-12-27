"""Build development examples and annotation-free EDB inputs independently."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from scipy.signal import resample_poly
from confirm import (BEATS, FS, N, ROOT, STEP, check_lock, evaluate_events, exclusions, features,
                     np, processing, require, sha, wfdb)
from prepare import DATA, DIGEST, SPLIT, unmatched, subject
import incart_fetch
import svdb_fetch
import edb_fetch
from wave_features import encode

RUN = ROOT / "runtime" / "wave"
SOURCES = {"mit": (DATA, 360), "svdb": (svdb_fetch.DATA, 128),
           "incart": (incart_fetch.DATA, 257), "edb": (edb_fetch.DATA, 250)}


def training_ids():
    for rid in SPLIT["dev"]:
        for ext in (".hea", ".atr", ".dat"):
            require(sha(DATA / (rid + ext)) == DIGEST[rid+ext], "Invalid MIT input")
    groups = {"mit": sorted(SPLIT["dev"])}
    for db, mod in (("svdb", svdb_fetch), ("incart", incart_fetch)):
        groups[db] = mod.files()
        require(groups[db] == mod.files(labels=True), "Missing annotations")
    return [(db, rid) for db, ids in groups.items() for rid in ids]


def split(ids):
    rng = np.random.default_rng(20261228)
    val = set()
    def key(db, rid):
        return (db, subject(rid) if db == "mit" else rid)
    for name in ("mit","svdb","incart"):
        group = sorted({key(db, rid) for db, rid in ids if db == name})
        val.update(group[i] for i in rng.permutation(len(group))[:round(len(group)/5)])
    return [pair for pair in ids if key(*pair) not in val], [pair for pair in ids if key(*pair) in val]


def targets(db, rid, primary, length):
    directory, rate = SOURCES[db]
    ann = wfdb.rdann(str(directory / rid), "atr")
    ann.sample = np.rint(ann.sample.astype(float)*FS/rate).astype(int)
    ref = np.array([s for s, t in zip(ann.sample, ann.symbol, strict=True) if t in BEATS], dtype=int)
    regions = [(a, min(b, length)) for a,b in exclusions(ann, length) if a < length]
    y = np.zeros((2, N*10), dtype=np.int32)
    start = 0
    for end, resume in [*regions, (length, length)]:
        p = primary[(primary >= start) & (primary < end)]
        r = ref[(ref >= start) & (ref < end)]
        for row, missed in enumerate(unmatched(r, p)):
            y[row] += np.bincount(missed // FS, minlength=N*10)[:N*10].astype(np.int32)
        start = resume
    y = y.reshape(2, N, 10).transpose(1, 0, 2)
    check = evaluate_events(ref, primary, length, regions)
    require(np.array_equal(y.sum(2), np.stack(check, axis=1)), "Scoring mismatch")
    return y


def cache_path(db, rid):
    return RUN / f"{db}-{rid}.npz"


def prepare(pair):
    db, rid = pair
    directory, rate = SOURCES[db]
    # In EDB only the first 30 min are visible, including to the QRS algorithms.
    rec = wfdb.rdrecord(str(directory / rid), channels=[0], sampto=rate*1800 if db == "edb" else None)
    x = rec.p_signal[:, 0]
    require(rec.fs == rate and np.isfinite(x).all(), "Unexpected source " + rid)
    if rate != FS:
        x = resample_poly(x, FS, rate)
    require(N * STEP <= len(x) < (N+1) * STEP, "Unexpected length")
    p = processing.xqrs_detect(x, FS, verbose=False)
    q = processing.gqrs_detect(sig=x, fs=FS)
    arrays = dict(channels=encode(x,p,q,N), features=features(x,p,q), primary=p,
                  length=np.array(len(x)), lead=np.array(rec.sig_name[0]))
    if db != "edb":
        arrays["targets"] = targets(db, rid, p, len(x))
    np.savez(cache_path(db,rid), **arrays)
    return rid


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("partition", choices=["train", "edb"])
    args = parser.parse_args()
    check_lock()
    RUN.mkdir(exist_ok=True, parents=True)
    if args.partition == "edb":
        pairs = [("edb", r) for r in edb_fetch.files()]
    else:
        pairs = training_ids()
    with ProcessPoolExecutor(4) as workers:
        for k, _ in enumerate(workers.map(prepare, pairs), 1):
            if k%10 == 0 or k == len(pairs):
                print(k, "/", len(pairs), flush=True)
