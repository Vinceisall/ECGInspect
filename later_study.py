"""Follow-up block, after the first hour was analyzed. See calibration/temporal.md."""
import sys
from concurrent.futures import ProcessPoolExecutor
from calibration_study import (PUBLIC, RUN, ROOT, np, wfdb, FS, RATE, SEED, lt, edb, sha,
                               BLOCK, N, BEATS, encode, symmetric, processing, resample_poly,
                               require, fingerprint, sources, save_json, now, table,
                               evaluate_events, exclusions, inclusion, edb_data, adjust, deviance)
from guarded_counts import guarded, fit_exponent

OUT = RUN/"later"
LOCK = OUT/"lock.json"
START = 3600*RATE
END = 5400*RATE


def config(ids):
    return dict(sources={**sources(), **{n:sha(ROOT/n) for n in
        ["guarded_counts.py","later_fetch.py","later_study.py","calibration/temporal.md","calibration/edb.json"]}},
        signals={rid:sha(lt.DATA/(rid+".later")) for rid in ids})


def infer(rid):
    h = wfdb.rdheader(str(lt.DATA/rid))
    require(h.n_sig == 2 and h.fs == RATE and h.fmt == ["16","16"] and h.sig_len >= END
            and h.units[0]=="mV", "Signal format mismatch")
    raw = np.fromfile(lt.DATA/(rid+".later"), dtype="<i2").reshape(-1,2)[:,0]
    require(len(raw)==1800*RATE and not (raw==-32768).any(), "Invalid sample")
    x = resample_poly((raw.astype(float)-h.baseline[0])/h.adc_gain[0], FS, RATE)
    p = processing.xqrs_detect(x, FS, verbose=False)
    q = processing.gqrs_detect(sig=x, fs=FS)
    data = dict(primary=p, raw=symmetric(encode(x,p,q,N)).sum((1,2)).astype(float))
    np.savez(OUT/(rid+".npz"), **data)
    return fingerprint(data)


def freeze():
    require(not LOCK.exists(), "Already frozen")
    OUT.mkdir(parents=True,exist_ok=True)
    ids = lt.files()
    stamp = config(ids)
    if (PUBLIC/"later/lock.json").exists():
        require(stamp["signals"]==edb.read(PUBLIC/"later/lock.json")["signals"], "Range hashes differ")
    _, x, y = edb_data()
    exponent = fit_exponent(x,y)
    with ProcessPoolExecutor(5) as pool:
        records = {}
        for i, (rid, digest) in enumerate(zip(ids,pool.map(infer,ids),strict=True),1):
            records[rid] = digest
            if i%12==0:
                print(i,flush=True)
    require(stamp==config(ids), "Config changed")
    save_json(LOCK,dict(utc=now(),records=records,exponent=exponent,**stamp))


def labels(rid,p):
    a = wfdb.rdann(str(lt.DATA/rid),"atr",sampto=END+RATE*60)
    ref = np.array([s for s,t in zip(a.sample,a.symbol,strict=True) if t in BEATS],dtype=int)
    before, after = ref[ref < START], ref[ref >= END]
    around = np.r_[before[-1:], ref[(ref>=START)&(ref<END)], after[:1]]
    rel = (around.astype(float)-START)/RATE
    left = 10*np.arange(N)
    ok = np.ones(N,bool)
    if not len(before):
        ok &= left >= rel[0]
    for l,r in zip(rel,np.r_[rel[1:],1800.],strict=True):
        if r-l>10:
            ok &= (left+10<=l)|(left>=r)
    a.sample = np.rint(a.sample.astype(float)*FS/RATE).astype(int)
    regions = [(max(2*BLOCK,l)-2*BLOCK,min(3*BLOCK,r)-2*BLOCK)
               for l,r in exclusions(a,3*BLOCK) if l<3*BLOCK and r>2*BLOCK]
    fn,fp = evaluate_events(np.rint(rel*FS).astype(int),p,BLOCK,regions)
    return fn+fp,ok


def score():
    stamp = edb.read(LOCK)
    ids = lt.files()
    require(all(stamp[k]==v for k,v in config(ids).items()),"Inputs changed")
    require(ids==lt.files(labels=True),"Missing references")
    data = []
    for rid in ids:
        with np.load(OUT/(rid+".npz")) as z:
            arrays = dict(z)
        require(fingerprint(arrays)==stamp["records"][rid],"Predictions changed")
        data.append(arrays)
    raw = np.stack([a["raw"] for a in data])
    pred = dict(raw=raw,power=adjust(raw,edb.read(PUBLIC/"edb.json")["power"]),
                guarded=guarded(raw,stamp["exponent"]))
    y,ok = map(np.stack,zip(*(labels(i,a["primary"]) for i,a in zip(ids,data,strict=True))))
    summary = {}
    for label, valid in (("supported",ok),("all",np.ones_like(ok))):
        n = valid.sum(1)
        require(n.min()>0,"Empty record")
        rows, bins, group = [], [], {}
        idx = np.random.default_rng(SEED).integers(len(ids),size=(10000,len(ids)))
        base = (deviance(raw,y)*valid).sum(1)
        truth = (y*valid).sum(1)
        band = np.digitize(raw,[.01,.05,.2,1,5])
        for key,p in pred.items():
            require(np.array_equal(np.argsort(raw,axis=1,kind="stable"),
                                   np.argsort(p,axis=1,kind="stable")), "Rank inversion")
            d = (deviance(p,y)*valid).sum(1)
            mu = (p*valid).sum(1)
            gain = base-d
            ci = np.quantile(gain[idx].sum(1)/n[idx].sum(1),[.025,.975])
            hits = np.array([inclusion(v,18)@t for v,t in zip(p,y*valid,strict=True)])
            group[key] = dict(n=n.sum(), actual=truth.sum(), total=mu.sum(), mae=abs(truth-mu).mean(),
                deviance=d.sum()/n.sum(), gain=gain.sum()/n.sum(), ci=ci.tolist(),
                wins=(gain>0).sum(), losses=(gain<0).sum(), covered=hits.sum())
            for i,rid in enumerate(ids):
                rows.append(dict(record=rid,method=key,n=n[i],actual=truth[i],predicted=mu[i],
                                 deviance=d[i]/n[i],gain=gain[i]/n[i],covered=hits[i]))
            for j in range(6):
                mask = valid & (band==j)
                if mask.any():
                    bins.append(dict(method=key,band=j,n=mask.sum(),actual=y[mask].mean(),
                                     predicted=p[mask].mean()))
        summary[label] = group
        table(OUT/(label+"-records.csv"),rows)
        table(OUT/(label+"-bins.csv"),bins)
    save_json(OUT/"results.json",summary)
    save_json(OUT/"receipt.json",dict(utc=now(),files={p.name:sha(p) for p in sorted(OUT.iterdir())
         if p.suffix in (".json",".csv") and p.name!="receipt.json"}))


if __name__ == "__main__":
    {"predict":freeze,"score":score}[sys.argv[1]]()

