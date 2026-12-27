"""Frozen LTSTDB signal-only predictions, followed by a separate scoring stage."""
import argparse
from concurrent.futures import ProcessPoolExecutor

from confirm import (ROOT, N, FS, STEP, BEATS, evaluate_events, exclusions, processing,
                     require, wfdb, np, now, sha, save_json, table, fingerprint)
from scipy.signal import resample_poly
from study import inclusion
from wave_infer import symmetric
from wave_features import encode
from wave_eval import read, sources as wave_sources
from transfer_model import adapt, apply, describe, guarded
from count_calibration import adjust, deviance
import ltst_fetch as db

PUB=ROOT/"transfer"
OUT=ROOT/"runtime/transfer/ltst"
LOCK=OUT/"prediction-lock.json"
SEED=20261230
BLOCK=N*STEP
METHODS=("raw","v8_power","v8_guarded","guarded","fixed","adaptive")


def sources():
    names=["transfer/plan.md","transfer/model.json","transfer/fixed.json","transfer/development.csv",
           "transfer_study.py","transfer_source.py","transfer_fit.py","transfer_model.py",
           "ltst_fetch.py","calibration/edb.json","calibration/later/lock.json","count_calibration.py",
           "guarded_counts.py","calibration_study.py","ltaf_fetch.py"]
    return {**wave_sources(),**{n:sha(ROOT/n) for n in names}}


def signal(rid):
    # Byte range starts at a whole 212 sample pair. Read it as a local 30-minute WFDB record.
    header=wfdb.rdheader(str(db.DATA/rid))
    require(header.fs==db.RATE and header.n_sig==int(rid[1]) and
            set(header.fmt)=={"212"} and header.units[0]=="mV" and
            header.sig_len>=5400*db.RATE and not any(header.byte_offset),
            "Unexpected format "+rid)
    rec=wfdb.rdrecord(str(db.DATA/rid),channels=[0],sampto=1800*db.RATE)
    x=rec.p_signal[:,0]
    require(np.isfinite(x).all() and len(x)==1800*db.RATE,"Invalid samples "+rid)
    return resample_poly(x,FS,db.RATE)


def predict_one(rid):
    import time
    path=db.DATA/(rid+".dat")
    for _ in range(450):
        if path.exists() and path.stat().st_size==db.size(rid) and (db.DATA/(rid+".hea")).exists():
            break
        time.sleep(2)
    else:
        raise ValueError("Missing signal "+rid)
    digest=sha(path)
    header=sha(db.DATA/(rid+".hea"))
    x=signal(rid)
    p=processing.xqrs_detect(x,FS,verbose=False)
    q=processing.gqrs_detect(sig=x,fs=FS)
    channels=encode(x,p,q,N)
    raw=symmetric(channels).sum((1,2)).astype(float)
    z,_=describe(channels,raw)
    adaptive,info=adapt(channels,raw)
    fixed=read(PUB/"fixed.json")
    a=dict(primary=p,raw=raw,adaptive=adaptive,fixed=apply(raw,z,fixed),
           guarded=guarded(raw,fixed["exponent"]),
           v8_power=adjust(raw,read(ROOT/"calibration/edb.json")["power"]),
           v8_guarded=guarded(raw,read(ROOT/"calibration/later/lock.json")["exponent"]))
    np.savez(OUT/(rid+".npz"),**a)
    return fingerprint(a),dict(record=rid,**info),digest,header


def signals(ids):
    return {rid:sha(db.DATA/(rid+".dat")) for rid in ids}


def freeze():
    require(not LOCK.exists(),"Already frozen")
    OUT.mkdir(parents=True,exist_ok=True)
    config=sources()
    require(sha(db.DATA/"SHA256SUMS.txt")==db.MANIFEST,"Manifest mismatch")
    ids=sorted((db.DATA/"RECORDS").read_text().split())
    require(len(ids)==86 and all(len(r)==6 and r[0]=="s" and r[1:].isdigit() for r in ids),"Record IDs")
    digests,headers={},{}
    records,info={},[]
    with ProcessPoolExecutor(5) as pool:
        for k,(rid,(digest,row,sig,hdr)) in enumerate(zip(ids,pool.map(predict_one,ids),strict=True),1):
            digests[rid],headers[rid]=sig,hdr
            records[rid]=digest
            info.append(row)
            if k%10==0:
                print(k,flush=True)
    require(ids==db.files() and headers=={i:sha(db.DATA/(i+".hea")) for i in ids},"Header mismatch")
    if (PUB/"prediction-lock.json").exists():
        require(read(PUB/"prediction-lock.json")["signals"]==digests,"Signal hash mismatch")
    require(config==sources() and signals(ids)==digests,"Inputs changed")
    table(OUT/"profiles.csv",info)
    save_json(LOCK,dict(utc=now(),sources=config,signals=digests,records=records,
                        profiles=sha(OUT/"profiles.csv")))
    print("Frozen",sha(LOCK))


def support(ref,regions):
    # Coordinates are relative to the start of the extracted signal.
    left=np.arange(N)*STEP
    valid=np.ones(N,bool)
    beats=ref[(ref>=0)&(ref<BLOCK)]
    if not len(beats):
        return np.zeros_like(valid)
    prior=ref[ref<0][-1:]
    after=ref[ref>=BLOCK][:1]
    bounds=np.r_[prior,beats,after]
    gaps=[(a,b) for a,b in zip(bounds[:-1],bounds[1:]) if b-a>10*FS]
    if not len(prior):
        gaps.append((0,beats[0]))
    if not len(after):
        gaps.append((beats[-1],BLOCK))
    for a,b in [*regions,*gaps]:
        valid &= (left>=b)|(left+STEP<=a)
    return valid


def labels(rid,p):
    ann=wfdb.rdann(str(db.DATA/rid),"atr",sampto=5460*db.RATE)
    ann.sample=np.rint(ann.sample.astype(float)*FS/db.RATE).astype(int)
    ref=np.array([s for s,t in zip(ann.sample,ann.symbol,strict=True) if t in BEATS],int)-2*BLOCK
    regions=[(max(a,2*BLOCK)-2*BLOCK,min(b,3*BLOCK)-2*BLOCK)
             for a,b in exclusions(ann,3*BLOCK) if a<3*BLOCK and b>2*BLOCK]
    fn,fp=evaluate_events(ref,p,BLOCK,regions)
    return fn+fp,support(ref,regions)


def paired(ids,nums,den):
    persons,ix=np.unique([rid[:-1] for rid in ids],return_inverse=True)
    a=np.bincount(ix,weights=nums)
    b=np.bincount(ix,weights=den)
    take=np.random.default_rng(SEED).integers(len(persons),size=(10000,len(persons)))
    mass=b[take].sum(1)
    usable=mass>0
    if not usable.any():
        return None
    boot=a[take].sum(1)[usable]/mass[usable]
    mask=b.sum()>b
    leave=(a.sum()-a[mask])/(b.sum()-b[mask])
    return dict(delta=a.sum()/b.sum(),ci=np.quantile(boot,[.025,.975]).tolist(),
                people=len(persons),wins=int((a>0).sum()),losses=int((a<0).sum()),
                ties=int((a==0).sum()),resamples=int(usable.sum()),
                leave_one=[leave.min(),leave.max()] if leave.size else None)


def evaluate(ids,pred,y,valid):
    methods={}
    rows=[]
    count=valid.sum(1)
    actual=(y*valid).sum(1)
    for key in METHODS:
        x=pred[key]
        d=(deviance(x,y)*valid).sum(1)
        mu=(x*valid).sum(1)
        weights=np.stack([inclusion(v,18) for v in x])
        hit=(weights*y*valid).sum(1)
        changed=abs(weights-np.stack([inclusion(v,18) for v in pred["raw"]])).sum(1)/2
        methods[key]=dict(deviance=d.sum()/count.sum(),total=mu.sum(),mae=abs(mu-actual).mean(),
                          covered=hit.sum(),coverage=hit.sum()/actual.sum() if actual.sum() else None,
                          swapped=changed.sum())
        if key=="guarded":
            base_d,base_hit=d,hit
        if key=="adaptive":
            gain=paired(ids,base_d-d,count)
            coverage=paired(ids,hit-base_hit,actual)
            vs_fixed=paired(ids,((deviance(pred["fixed"],y)-deviance(x,y))*valid).sum(1),count)
            vs_raw=paired(ids,((deviance(pred["raw"],y)-deviance(x,y))*valid).sum(1),count)
        for i,rid in enumerate(ids):
            rows.append(dict(record=rid,subject=rid[:-1],method=key,valid=count[i],
                             actual=actual[i],total=mu[i],loss_sum=d[i],covered=hit[i],swapped=changed[i]))
    return dict(records=len(ids),valid=count.sum(),actual=actual.sum(),methods=methods,
                gain=gain,coverage_gain=coverage,vs_fixed=vs_fixed,vs_raw=vs_raw),rows


def score(fetch):
    ids=db.files()
    lock=read(LOCK)
    require(lock["sources"]==sources() and signals(ids)==lock["signals"] and
            sorted(lock["records"])==ids and sha(OUT/"profiles.csv")==lock["profiles"],"Changed inputs")
    arrays=[]
    for rid in ids:
        with np.load(OUT/(rid+".npz")) as z:
            row=dict(z)
        require(fingerprint(row)==lock["records"][rid],"Prediction mismatch "+rid)
        arrays.append(row)
    require(db.files(labels=True,download=fetch)==ids,"Record mismatch")
    y,valid=map(np.stack,zip(*(labels(i,a["primary"]) for i,a in zip(ids,arrays,strict=True))))
    pred={m:np.stack([a[m] for a in arrays]) for m in METHODS}
    group,rows=evaluate(ids,pred,y,valid)
    all_windows,_=evaluate(ids,pred,y,np.ones_like(valid))
    three=np.array([i.startswith("s3") for i in ids])
    subgroup,_=evaluate([i for i in ids if i.startswith("s3")],
                       {m:a[three] for m,a in pred.items()},y[three],valid[three])
    table(OUT/"records.csv",rows)
    save_json(OUT/"summary.json",dict(main=group,all=all_windows,three=subgroup))
    save_json(OUT/"receipt.json",dict(utc=now(),lock=sha(LOCK),results={
        name:sha(OUT/name) for name in ("summary.json","records.csv","profiles.csv")}))
    print(group["gain"],group["coverage_gain"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["predict","score"])
    parser.add_argument("--fetch-labels",action="store_true")
    args=parser.parse_args()
    if args.stage=="predict":
        freeze()
    else:
        score(args.fetch_labels)