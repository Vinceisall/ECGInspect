"""Post-score sensitivity checks. Never replace the original endpoint or rankings."""
from concurrent.futures import ProcessPoolExecutor
from deep_predict import (RUN, LOCK, ROOT, N, BLOCK, FS, STEP, sha, read, tasks, inputs, sources, st,
                          long, require, key, np, fingerprint, processing, wfdb, resample_poly,
                          encode, save_json, deep_fetch)
from deep_study import labels, paired, top, table
from transfer_model import adapt
from confirm import BEATS


def gaps(beats):
    """Longest consecutive reference gap touching each ten-second segment."""
    out = np.zeros(N)
    for a, b in zip(beats[:-1], beats[1:]):
        if a >= BLOCK or b <= 0:
            continue
        sl = slice(max(a//STEP, 0), min((b-1)//STEP+1, N))
        out[sl] = np.maximum(out[sl], (b-a)/FS)
    return out


def audit(item):
    db, rid, j = item
    with np.load(RUN/(key(item)+".npz")) as f:
        data = dict(f)
    require(fingerprint(data)==read(LOCK)["records"][key(item)], "Prediction mismatch")
    p = data["primary"]
    y, valid = labels(item, p)
    rate = st.RATE if db=="st" else 128
    ann = wfdb.rdann(str((st.DATA if db=="st" else long.DATA)/rid), "atr",
                     sampto=((j+1)*1800+60)*rate)
    beats = np.rint(np.array([a for a,s in zip(ann.sample,ann.symbol,strict=True)
                              if s in BEATS])*float(FS)/rate).astype(int)-j*BLOCK
    gap = gaps(beats)
    start = 0 if db=="st" else j*1800*rate
    path = (deep_fetch.DATA if db=="st" else long.DATA)/rid
    rec = wfdb.rdrecord(str(path), sampfrom=start, sampto=start+1800*rate, channels=[0])
    x = resample_poly(rec.p_signal[:,0], FS, rate)
    ch = encode(x, p, processing.gqrs_detect(sig=x,fs=FS), N)
    old, _ = adapt(ch, data["raw"][0])
    forecasts = dict(original=data["raw"][0], old=old, one=data["members"][0],
                     average=data["raw"].mean(axis=0), center=data["center"])
    ranks = {k:top(data[k]) for k in ("deep","previous","center")}
    result = []
    for limit in (10,5,3):
        keep = valid & (gap <= limit)
        if limit==10:
            require(np.array_equal(keep,valid), "Different primary exclusion")
        error = abs(y-data["center"])*keep
        row = dict(cohort=db,record=rid,block=j,limit=limit,valid=int(keep.sum()),actual=int(y[keep].sum()),
                   active=int((keep & (y>0)).sum()))
        for k,z in forecasts.items():
            loss = abs(y-z)*keep
            row["ae_"+k] = loss.sum()
            row["nonzero_"+k] = loss[y>0].sum()
            row["hits_"+k] = int((y*keep)[top(z)[:18]].sum())
        for k, order in ranks.items():
            row["captured_"+k] = error[order[:18]].sum()
        candidates = ranks["deep"][18:]
        missed = candidates[keep[candidates]]
        if len(missed):
            ix = int(missed[np.argmax(error[missed])])
            row.update(segment=ix, gap=gap[ix], missed=error[ix], observed=int(y[ix]),
                       predicted=data["center"][ix], sd=data["deep"][ix])
        else:
            row.update(segment=-1,gap=0,missed=0,observed=0,predicted=0,sd=0)
        result.append(row)
    return result


def summarize(rows):
    def col(k):
        return np.array([float(r[k]) for r in rows])
    ids = [r["record"] for r in rows]
    n, ae = col("valid"), col("ae_center")
    out = dict(valid=int(n.sum()),actual=int(col("actual").sum()),active=int(col("active").sum()))
    for k in ("original","old","one","average","center"):
        out[k] = dict(mae=col("ae_"+k).sum()/n.sum(),
                      nonzero=col("nonzero_"+k).sum()/col("active").sum(),
                      hits=int(col("hits_"+k).sum()))
    for k in ("old","one","original"):
        out["vs_"+k] = paired(ids,col("ae_"+k)-ae,n)
    out["avg_vs_raw"] = paired(ids,col("ae_original")-col("ae_average"),n)
    out["vs_previous"] = paired(ids,col("captured_deep")-col("captured_previous"),ae)
    out["largest"] = max(rows, key=lambda r:r["missed"])
    return out


if __name__=="__main__":
    stamp = read(LOCK)
    require(stamp["sources"]==sources() and stamp["signals"]==inputs(), "Changed sources")
    st.files(labels=True)
    long.files(labels=True)
    with ProcessPoolExecutor(5) as pool:
        rows = [r for block in pool.map(audit, tasks()) for r in block]
    report = {db:{str(k):summarize([r for r in rows if r["cohort"]==db and r["limit"]==k])
                  for k in (10,5,3)} for db in ("st","long")}
    table(RUN/"sensitivity.csv", rows)
    save_json(RUN/"sensitivity.json", dict(report=report, source=sha(ROOT/"deep_audit.py"),
              table=sha(RUN/"sensitivity.csv"), receipt=sha(RUN/"receipt.json")))

