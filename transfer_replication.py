"""Second external cohort. Keep all blocks of the same recording together."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from transfer_study import (PUB,ROOT,FS,BLOCK,BEATS,N,SEED,read,np,sha,require,save_json,
                            now,table,wfdb,processing,resample_poly,encode,symmetric,
                            sources,describe,adapt,apply,adjust,guarded,fingerprint,support,
                            exclusions,evaluate_events,evaluate,METHODS)
import ltdb_fetch as db

OUT=ROOT/"runtime/transfer/replication"
LOCK=OUT/"prediction-lock.json"
RATE=128
UNIT=1800*RATE


def config():
    require(sources()==read(PUB/"prediction-lock.json")["sources"],"Model or study changed")
    names=("transfer/prediction-lock.json","transfer/replication.md","transfer_replication.py","ltdb_fetch.py")
    return {**sources(), **{k:sha(ROOT/k) for k in names}}


def predict(pair):
    rid,j=pair
    rec=wfdb.rdrecord(str(db.DATA/rid),channels=[0],sampfrom=(2+j)*UNIT,sampto=(3+j)*UNIT)
    x=resample_poly(rec.p_signal[:,0],FS,RATE)
    require(len(x)==BLOCK and rec.fs==RATE and np.isfinite(x).all(),"Signal "+rid)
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
    tag=f"{rid}-{j:02d}"
    np.savez(OUT/(tag+".npz"),**a)
    return tag,fingerprint(a),info["fallback"]


def freeze():
    require(not LOCK.exists(),"Existing prediction lock")
    OUT.mkdir(parents=True,exist_ok=True)
    cfg=config()
    ids=db.files()
    mapping={}
    fallback=[]
    with ProcessPoolExecutor(5) as pool:
        for tag,digest,low in pool.map(predict,[(r,j) for r in ids for j in range(12)]):
            mapping[tag]=digest
            if low:
                fallback.append(tag)
            if len(mapping)%12==0:
                print(len(mapping),flush=True)
    require(cfg==config() and ids==db.files(),"Changed inputs")
    save_json(LOCK,dict(utc=now(),sources=cfg,records=mapping,fallback=fallback))


def score(fetch):
    stamp=read(LOCK)
    ids=db.files()
    require(config()==stamp["sources"] and sorted(stamp["records"])==
            sorted(f"{r}-{j:02d}" for r in ids for j in range(12)),"Wrong source/records")
    data={}
    for tag,digest in stamp["records"].items():
        with np.load(OUT/(tag+".npz")) as z:
            data[tag]=dict(z)
        require(fingerprint(data[tag])==digest,"Changed predictions")
    require(db.files(labels=True,download=fetch)==ids,"Annotation set")
    pred={key:np.stack([a[key] for a in data.values()]) for key in METHODS}
    y,valid=[],[]
    for rid in ids:
        ann=wfdb.rdann(str(db.DATA/rid),"atr",sampto=14*UNIT+RATE*60)
        ann.sample=np.rint(ann.sample.astype(float)*FS/RATE).astype(int)
        beats=np.array([s for s,t in zip(ann.sample,ann.symbol,strict=True) if t in BEATS],int)
        intervals=exclusions(ann,14*BLOCK)
        for j in range(12):
            start=(j+2)*BLOCK
            regions=[(max(0,a-start),min(BLOCK,b-start)) for a,b in intervals
                     if a<start+BLOCK and b>start]
            ref=beats-start
            fn,fp=evaluate_events(ref,data[f"{rid}-{j:02d}"]["primary"],BLOCK,regions)
            valid.append(support(ref,regions))
            y.append(fn+fp)
    # evaluate() removes exactly the final character when grouping IDs.
    tags=[rid+chr(65+j) for rid in ids for j in range(12)]
    summary,rows=evaluate(tags,pred,np.stack(y),np.stack(valid))
    require(summary["gain"]["people"]==7,"Wrong resampling unit")
    for row in rows:
        row["block"]=ord(row["record"][-1])-65
        row["record"]=row.pop("subject")
    table(OUT/"records.csv",rows)
    save_json(OUT/"summary.json",summary)
    save_json(OUT/"receipt.json",dict(utc=now(),lock=sha(LOCK),
              results={name:sha(OUT/name) for name in ("records.csv","summary.json")}))
    print(summary["gain"],summary["coverage_gain"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["predict","score"])
    p.add_argument("--fetch-labels",action="store_true")
    args=p.parse_args()
    if args.stage=="predict":
        freeze()
    else:
        score(args.fetch_labels)
