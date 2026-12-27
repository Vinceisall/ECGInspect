"""EDB calibration and locked LTAFDB evaluation. See calibration/plan.md."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from scipy.signal import resample_poly

from confirm import (BEATS, FS, N, ROOT, STEP, evaluate_events, exclusions, features,
                     fingerprint, now, np, processing, require, save_json, sha, table, wfdb)
from count_calibration import adjust, deviance, fit_counts, update_multiplier
from study import inclusion, predict
from wave_features import encode
from wave_infer import symmetric
import wave_eval as edb
import ltaf_fetch as lt

RUN = ROOT / "runtime/calibration"
PUBLIC = ROOT / "calibration"
LOCK = RUN / "prediction-lock.json"
SEED = 20261229
BLOCK = N * STEP
RATE = 128


def sources():
    files = ["calibration/plan.md", "count_calibration.py", "calibration_study.py",
             "ltaf_fetch.py", "wave/prediction-lock.json"]
    return {**edb.sources(), **{name: sha(ROOT/name) for name in files}}


def edb_data():
    stamp = edb.read(edb.LOCK)
    ids = edb.files()
    require(ids == edb.files(labels=True) == sorted(stamp["records"])
            and stamp["sources"] == edb.sources(), "Check EDB prediction lock")
    xs, ys = [], []
    for rid in ids:
        with np.load(edb.PRED/(rid+".npz")) as z:
            a = dict(z)
        require(fingerprint(a) == stamp["records"][rid], "Changed EDB data")
        xs.append(a["wave"].sum((1, 2)))
        ys.append(edb.targets("edb", rid, a["primary"], BLOCK).sum((1, 2)))
    return ids, np.array(xs, float), np.array(ys)


def fit_both(x, y):
    return {m: fit_counts(x, y, power=m == "power") for m in ("scale", "power")}


def crossfit(x, y, groups):
    groups = np.asarray(groups)
    maps = {m: np.zeros_like(x, dtype=float) for m in ("scale", "power")}
    fits = {}
    for key in np.unique(groups):
        held = groups == key
        pars = fit_both(x[~held], y[~held])
        fits[str(key)] = pars
        for m, p in pars.items():
            maps[m][held] = adjust(x[held], p)
    return maps, fits


def predict_one(rid):
    pooled = edb.read(ROOT / "wave/pooled.json")
    data = {}
    for k in (0, 1):
        rec = wfdb.rdrecord(str(lt.DATA/rid), channels=[0], sampfrom=k*1800*RATE,
                            sampto=(k+1)*1800*RATE)
        x = resample_poly(rec.p_signal[:, 0], FS, RATE)
        require(len(x) == BLOCK and rec.fs == RATE and np.isfinite(x).all(), "Invalid signal "+rid)
        p = processing.xqrs_detect(x, FS, verbose=False)
        q = processing.gqrs_detect(sig=x, fs=FS)
        data[f"p{k}"] = p
        data[f"cnn{k}"] = symmetric(encode(x, p, q, N)).sum((1, 2))
        data[f"base{k}"] = predict(pooled, features(x, p, q))
    np.savez(RUN/(rid+".npz"), **data)
    return fingerprint(data)


def signals(ids):
    return {rid: sha(lt.DATA/(rid+".dat")) for rid in ids}


def freeze():
    require(not LOCK.exists(), "Existing lock. Use score or a fresh workspace")
    before = sources()
    ids, x, y = edb_data()
    profile = fit_both(x, y)
    save_json(RUN/"edb.json", profile)
    ids = lt.files()
    digests = signals(ids)
    if (PUBLIC/"prediction-lock.json").exists():
        require(edb.read(PUBLIC/"prediction-lock.json")["signals"] == digests, "Signal digest mismatch")
    records = {}
    with ProcessPoolExecutor(4) as pool:
        for i, (rid, digest) in enumerate(zip(ids, pool.map(predict_one, ids), strict=True), 1):
            records[rid] = digest
            if i % 7 == 0:
                print("Predicted", i, flush=True)
    require(before == sources() and signals(ids) == digests, "Input changed")
    save_json(LOCK, dict(utc=now(), sources=before, profile=sha(RUN/"edb.json"),
                         signals=digests, records=records))
    print("Locked", sha(LOCK))


def truth(rid, data):
    ann = wfdb.rdann(str(lt.DATA/rid), "atr", sampto=RATE*3600 - 1)
    ann.sample = np.rint(ann.sample.astype(float)*FS/RATE).astype(int)
    ref = np.array([s for s, t in zip(ann.sample, ann.symbol, strict=True) if t in BEATS], dtype=int)
    regions = exclusions(ann, 2*BLOCK)
    rows = []
    for k in (0, 1):
        start, end = k*BLOCK, (k+1)*BLOCK
        sub = [(max(a, start)-start, min(b, end)-start)
               for a, b in regions if b > start and a < end]
        fn, fp = evaluate_events(ref-start, data[f"p{k}"], BLOCK, sub)
        rows.append([fn, fp])
    return np.array(rows)


def report(name, ids, raw, y, methods, base=None):
    summary, records, bins = {}, [], []
    d0 = deviance(raw, y).mean(1)
    band = np.digitize(raw, [.01, .05, .2, 1, 5])
    w = np.stack([inclusion(v, 18) for v in raw])
    for m, x in {"raw": raw, **methods}.items():
        d = deviance(x, y).mean(1)
        delta = d0 - d
        weights = np.stack([inclusion(v, 18) for v in x])
        require(np.array_equal(w, weights), "Changed top 18")
        err = x.sum(1) - y.sum(1)
        leave = (delta.sum()-delta)/(len(delta)-1)
        item = dict(total=x.sum(), actual=y.sum(), mae=abs(err).mean(), deviance=d.mean(),
                    gain=delta.mean(), wins=int((delta > 0).sum()), losses=int((delta < 0).sum()),
                    leave_one_range=[leave.min(), leave.max()], covered=(w*y).sum())
        if name == "first" and m in ("scale", "power") or name == "next":
            idx = np.random.default_rng(SEED).integers(len(ids), size=(10000, len(ids)))
            item["ci"] = np.quantile(delta[idx].mean(axis=1), [.025, .975]).tolist()
        summary[m] = item
        for i, rid in enumerate(ids):
            records.append(dict(record=rid, method=m, actual=y[i].sum(), predicted=x[i].sum(),
                                deviance=d[i], gain=delta[i], covered=w[i]@y[i]))
        for j in range(6):
            mask = band == j
            if mask.any():
                bins.append(dict(method=m, band=j, n=mask.sum(), predicted=x[mask].mean(),
                                 actual=y[mask].mean()))
    if base is not None:
        hits = np.array([inclusion(v, 18) @ t for v, t in zip(base, y, strict=True)])
        gap = (w*y).sum(1) - hits
        idx = np.random.default_rng(SEED).integers(len(ids), size=(10000, len(ids)))
        boot = gap[idx].sum(1)/y.sum(1)[idx].sum(1)
        summary["pooled"] = dict(covered=hits.sum(), cnn_minus_pooled=gap.sum()/y.sum(),
                                 ci=np.quantile(boot, [.025, .975]).tolist())
    table(RUN/(name+"-records.csv"), records)
    table(RUN/(name+"-bins.csv"), bins)
    save_json(RUN/(name+".json"), summary)
    for key, row in summary.items():
        print(name, key, {k:round(float(v), 6) for k,v in row.items() if not isinstance(v, list)})


def internal():
    ids, x, y = edb_data()
    methods, fits = crossfit(x, y, list(map(edb.person, ids)))
    report("internal", ids, x, y, methods)
    save_json(RUN/"internal-fits.json", fits)
    print(fit_both(x, y))


def score(fetch):
    stamp = edb.read(LOCK)
    ids = lt.files()
    require(stamp["sources"] == sources() and sorted(stamp["records"]) == ids
            and sha(RUN/"edb.json") == stamp["profile"]
            and stamp["signals"] == signals(ids), "Input mismatch")
    data = {}
    for rid in ids:
        with np.load(RUN/(rid+".npz")) as z:
            data[rid] = dict(z)
        require(fingerprint(data[rid]) == stamp["records"][rid], "Prediction mismatch")
    profile = edb.read(RUN/"edb.json")
    require(lt.files(labels=True, download=fetch) == ids, "Annotation mismatch")
    y = np.array([truth(i, data[i]) for i in ids]).sum(2)
    x, next_x, base = [np.array([data[i][key] for i in ids], float)
                       for key in ("cnn0", "cnn1", "base0")]
    methods = {key: adjust(x, pars) for key, pars in profile.items()}
    groups = np.random.default_rng(SEED).permutation(len(ids)) % 6
    local, fits = crossfit(x, y[:, 0], groups)
    methods.update({"local_"+key: v for key, v in local.items()})
    save_json(RUN/"local-fits.json", dict(folds=dict(zip(ids, groups.tolist())), fits=fits))
    report("first", ids, x, y[:, 0], methods, base)
    future = {"power": adjust(next_x, profile["power"])}
    for top in (18, 180):
        factor = [update_multiplier(v, t, top) for v, t in zip(x, y[:, 0], strict=True)]
        future[f"feedback{top}"] = next_x*np.array(factor)[:, None]
    report("next", ids, next_x, y[:, 1], future)
    save_json(RUN/"receipt.json", dict(utc=now(), lock=sha(LOCK), results={
        p.name:sha(p) for p in sorted(RUN.iterdir()) if p.suffix in (".json", ".csv")
        and p.name not in ("receipt.json", LOCK.name)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["internal", "predict", "score"])
    parser.add_argument("--fetch-labels", action="store_true")
    args = parser.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    if args.stage == "internal":
        internal()
    elif args.stage == "predict":
        freeze()
    else:
        score(args.fetch_labels)

