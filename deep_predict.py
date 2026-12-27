"""Seal all predictions before the later time windows are scored."""
from concurrent.futures import ProcessPoolExecutor
from confirm import (ROOT, FS, N, STEP, sha, now, wfdb, processing, fingerprint, require,
                     save_json, np)
from deep_model import estimate, PUB
from risk_study import sources as earlier_sources, st, long, key, read
from wave_features import encode
from scipy.signal import resample_poly
import deep_fetch

RUN = ROOT / "runtime" / "deep"
LOCK = RUN / "prediction-lock.json"
BLOCK = N * STEP


def sources():
    prior = earlier_sources()
    require(prior == read(ROOT/"risk/prediction-lock.json")["sources"], "Changed prior source")
    names = ["deep/plan.md", "deep_model.py", "deep_train.py", "deep_predict.py",
             "deep_fetch.py", "risk/prediction-lock.json", "confirm.py", "prepare.py", "study.py"]
    names.extend("deep/" + p.name for p in sorted(PUB.glob("net*.json")))
    return {**prior, **{name: sha(ROOT/name) for name in names}}


def inputs():
    previous = read(ROOT/"risk/prediction-lock.json")["signals"]
    current = {r: sha(deep_fetch.DATA/(r+".dat")) for r in deep_fetch.files()}
    for r, h in current.items():
        require(h not in (previous[r], sha(st.DATA/(r+".dat"))), "Repeated time range "+r)
    return {**current, **{r: sha(long.DATA/(r+".dat")) for r in long.files()}}


def tasks():
    return ([("st", r, 6) for r in deep_fetch.subjects()] +
            [("long", r, j) for r in long.files() for j in range(26, 38)
             if (j+1)*1800*128 <= wfdb.rdheader(str(long.DATA/r)).sig_len])


def predict(item):
    cohort, rid, j = item
    is_st = cohort == "st"
    path = (deep_fetch.DATA if is_st else long.DATA)/rid
    rate = st.RATE if is_st else 128
    start = 0 if is_st else j*1800*rate
    require(wfdb.rdheader(str(path)).sig_len >= (j+1)*1800*rate, "Short recording "+rid)
    rec = wfdb.rdrecord(str(path), sampfrom=start, sampto=start+1800*rate, channels=[0])
    x = resample_poly(rec.p_signal[:, 0], FS, rate)
    require(rec.fs == rate and len(x) == BLOCK and np.isfinite(x).all(), "Invalid signal "+rid)
    p = processing.xqrs_detect(x, FS, verbose=False)
    q = processing.gqrs_detect(sig=x, fs=FS)
    data = estimate(encode(x, p, q, N))
    data["primary"] = p
    np.savez(RUN/(key(item)+".npz"), **data)
    return fingerprint(data)


def freeze():
    require(not LOCK.exists(), "Existing prediction lock")
    RUN.mkdir(exist_ok=True, parents=True)
    cfg, signals = sources(), inputs()
    if (PUB/LOCK.name).exists():
        require(read(PUB/LOCK.name)["signals"] == signals, "Signal mismatch")
    blocks, records = tasks(), {}
    with ProcessPoolExecutor(5) as pool:
        for i, (block, h) in enumerate(zip(blocks, pool.map(predict, blocks), strict=True), 1):
            records[key(block)] = h
            if i % 10 == 0:
                print(i, flush=True)
    require(cfg == sources() and signals == inputs(), "Sources changed during inference")
    save_json(LOCK, dict(utc=now(), sources=cfg, signals=signals, records=records))
    print("Frozen", sha(LOCK))


if __name__ == "__main__":
    freeze()

