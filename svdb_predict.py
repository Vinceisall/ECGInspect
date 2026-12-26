"""Signal-only scoring and local prediction lock for the SVDB experiment."""
import json
from concurrent.futures import ProcessPoolExecutor

from confirm import (FS, MODEL, N, ROOT, STEP, check_lock, environment, features,
                     fingerprint, now, np, processing, require, save_json, sha, wfdb)
from prepare import DIGEST
from scipy.signal import resample_poly
from study import predict
from svdb_fetch import DATA, files

OUT = ROOT / "external"
RUN = ROOT / "runtime" / "svdb"
LOCK = RUN / "predictions.json"
SOURCES = ["external/plan.md", "svdb_fetch.py", "svdb_predict.py",
           "validation/protocol-lock.json", "validation/model.json"]


def sources():
    check_lock()
    return {s: sha(ROOT / s) for s in SOURCES}


def lex_rank(first, second):
    """Assign one comparable ordinal score per pair. Equal pairs stay tied."""
    a = np.column_stack((first, second))
    require(a.shape == (len(first), 2) and np.isfinite(a).all(), "Invalid ranking inputs")
    return np.unique(a, axis=0, return_inverse=True)[1].reshape(-1)


def detect(rid):
    require(sha(DATA / (rid + ".dat")) not in DIGEST.values(), "Duplicate waveform file")
    rec = wfdb.rdrecord(str(DATA / rid), channels=[0])
    x = rec.p_signal[:, 0]
    require(rec.fs == 128 and len(x) == 230400 and np.isfinite(x).all(), "Invalid input " + rid)
    y = resample_poly(x, FS, 128)
    require(len(y) == N * STEP, "Incorrect duration")
    p = processing.xqrs_detect(y, FS, verbose=False)
    q = processing.gqrs_detect(sig=y, fs=FS)
    f = features(y, p, q)
    model = json.loads(MODEL.read_text(encoding="utf-8"))["models"]["fusion"]
    arrays = dict(primary=np.asarray(p, dtype=int), secondary=np.asarray(q, dtype=int),
                  ratio=f[:, 1], rr=f[:, 2], fusion=predict(model, f))
    require(all(np.isfinite(v).all() for v in arrays.values()), "Nonfinite predictions")
    np.savez(RUN / (rid + ".npz"), **arrays)
    return rid, fingerprint(arrays)


def load_predictions():
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    require(sources() == lock["sources"], "Prediction sources changed")
    ids = files()
    require(sorted(lock["records"]) == ids, "Record list differs")
    cache = {}
    for rid in ids:
        with np.load(RUN / (rid + ".npz")) as archive:
            cache[rid] = dict(archive)
        require(fingerprint(cache[rid]) == lock["records"][rid], "Prediction changed " + rid)
    return cache


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    if LOCK.exists():
        print("Verified", len(load_predictions()), "locked predictions")
        return
    config = sources()
    ids = files()
    records = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for rid, digest in pool.map(detect, ids):
            records[rid] = digest
            if len(records) % 6 == 0:
                print("Predicted", len(records), flush=True)
    require(sources() == config, "Source changes during prediction")
    save_json(LOCK, dict(utc=now(), environment=environment(), sources=config, records=records))
    print("Prediction lock", sha(LOCK))


if __name__ == "__main__":
    main()
