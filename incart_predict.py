"""Predict INCART signals without downloading reference annotations."""
from concurrent.futures import ProcessPoolExecutor
import json

from confirm import (ROOT, FS, MODEL, N, STEP, check_lock, environment, features, fingerprint,
                     now, np, processing, require, save_json, sha, wfdb)
from incart_fetch import DATA, files
from scipy.signal import resample_poly
from study import predict

RUN = ROOT / "runtime" / "adaptive"
LOCK = RUN / "predictions.json"


def sources():
    check_lock()
    paths = ["adaptive/plan.md", "adaptive.py", "incart_fetch.py", "incart_predict.py",
             "validation/protocol-lock.json", "validation/model.json"]
    return {name: sha(ROOT / name) for name in paths}


def detect(rid):
    rec = wfdb.rdrecord(str(DATA / rid), channels=[0])
    x = rec.p_signal[:, 0]
    require(rec.fs == 257 and len(x) == 462600 and np.isfinite(x).all(), "Invalid INCART input " + rid)
    y = resample_poly(x, FS, 257)
    require(len(y) == N * STEP, "Duration changed")
    p = processing.xqrs_detect(y, FS, verbose=False)
    q = processing.gqrs_detect(sig=y, fs=FS)
    model = json.loads(MODEL.read_text(encoding="utf8"))["models"]["fusion"]
    scores = predict(model, features(y, p, q))
    require(np.isfinite(scores).all(), "Nonfinite scores")
    arrays = dict(primary=np.asarray(p, dtype=int), fusion=scores)
    np.savez(RUN / (rid + ".npz"), **arrays)
    return rid, fingerprint(arrays)


def verify():
    stamp = json.loads(LOCK.read_text(encoding="utf8"))
    require(stamp["sources"] == sources(), "Changed prediction sources")
    ids = files()
    require(sorted(stamp["records"]) == ids, "Incorrect INCART cohort")
    data = {}
    for rid in ids:
        with np.load(RUN / (rid + ".npz")) as z:
            data[rid] = dict(z)
        require(fingerprint(data[rid]) == stamp["records"][rid], "Changed prediction for " + rid)
    return data


if __name__ == "__main__":
    RUN.mkdir(exist_ok=True, parents=True)
    if LOCK.exists():
        print("Verified", len(verify()))
    else:
        config = sources()
        ids = files()
        records = {}
        with ProcessPoolExecutor(4) as pool:
            for rid, digest in pool.map(detect, ids):
                records[rid] = digest
                print("Predicted", rid, flush=True)
        require(config == sources(), "Source change during prediction")
        save_json(LOCK, dict(utc=now(), environment=environment(), sources=config, records=records))
        print("Lock", sha(LOCK))
