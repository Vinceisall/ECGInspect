"""Pre-specified later blocks. Generate and seal all scores before reading labels."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import math
from confirm import (ROOT,N,FS,STEP,BEATS,evaluate_events,exclusions,require,wfdb,processing,
                     np,now,sha,save_json,table,fingerprint)
from wave_infer import symmetric
from wave_features import encode
from scipy.signal import resample_poly
from transfer_study import support,read
from transfer_replication import config
from risk_model import infer,decision,interval,top,BUNDLE,SEED
import ltst_fetch as st
import risk_fetch
import ltdb_fetch as long

RUN=ROOT/"runtime/risk"
PUB=ROOT/"risk"
LOCK=RUN/"prediction-lock.json"
BLOCK=N*STEP
BUDGETS=(10,5,20,30)
METHODS=("cnn","adaptive","mean","risk")


def sources():
    files=["risk_model.py","risk_fit.py","risk_fetch.py","risk_study.py","risk/plan.md",
           "risk/bundle.json","transfer/records.csv","transfer/receipt.json"]
    return {**config(),**{n:sha(ROOT/n) for n in files}}


def tasks():
    return ([("st",rid,4) for rid in risk_fetch.files()]+
            [("long",rid,j) for rid in long.files() for j in range(14,26)])


def key(item):
    cohort,rid,j=item
    return f"{cohort}-{rid}-{j}"


def inputs():
    return {i:sha(risk_fetch.DATA/(i+".dat")) for i in risk_fetch.subjects()}


def predict_one(item):
    cohort,rid,j=item
    is_st=cohort=="st"
    rate=st.RATE if is_st else 128
    path=(risk_fetch.DATA if is_st else long.DATA)/rid
    start=0 if is_st else j*1800*rate
    rec=wfdb.rdrecord(str(path),sampfrom=start,sampto=start+1800*rate,channels=[0])
    x=resample_poly(rec.p_signal[:,0],FS,rate)
    require(rec.fs==rate and len(x)==BLOCK and np.isfinite(x).all(),"Invalid signal "+rid)
    p=processing.xqrs_detect(x,FS,verbose=False)
    q=processing.gqrs_detect(sig=x,fs=FS)
    ch=encode(x,p,q,N)
    raw=symmetric(ch).sum((1,2)).astype(float)
    adjusted,draws,fallback=infer(ch,raw)
    arrays=dict(primary=p,raw=raw,adjusted=adjusted,draws=draws,fallback=np.array(fallback))
    np.savez(RUN/(key(item)+".npz"),**arrays)
    return fingerprint(arrays)


def freeze():
    require(not LOCK.exists(),"Existing prediction lock")
    RUN.mkdir(exist_ok=True,parents=True)
    cfg=sources()
    blocks=tasks()
    sig=inputs()
    if (PUB/"prediction-lock.json").exists():
        require(read(PUB/"prediction-lock.json")["signals"]==sig,"Signal mismatch")
    records={}
    with ProcessPoolExecutor(5) as pool:
        for i,(block,h) in enumerate(zip(blocks,pool.map(predict_one,blocks),strict=True),1):
            records[key(block)]=h
            if i%10==0:
                print(i,flush=True)
    require(cfg==sources() and sig==inputs(),"Input changed")
    save_json(LOCK,dict(utc=now(),sources=cfg,signals=sig,records=records))
    print("Frozen",sha(LOCK))


def labels(item,p):
    cohort,rid,j=item
    db,rate=(st,st.RATE) if cohort=="st" else (long,128)
    ann=wfdb.rdann(str(db.DATA/rid),"atr",sampto=((j+1)*1800+60)*rate)
    ann.sample=np.rint(ann.sample.astype(float)*FS/rate).astype(int)
    start=j*BLOCK
    beats=np.array([s for s,t in zip(ann.sample,ann.symbol,strict=True) if t in BEATS],int)-start
    regions=[(max(a-start,0),min(b-start,BLOCK)) for a,b in exclusions(ann,start+BLOCK)
             if a<start+BLOCK and b>start]
    fn,fp=evaluate_events(beats,p,BLOCK,regions)
    return fn+fp,support(beats,regions)


def bounds_summary(mu,y,cfg):
    out={}
    for name in ("scaled","plain"):
        lo,hi=interval(mu,cfg[name],name=="scaled")
        penalty=20*max(lo-y,y-hi,0)
        out.update({name+"_lo":lo,name+"_hi":hi,name+"_hit":int(lo<=y<=hi),
                    name+"_width":hi-lo,name+"_score":hi-lo+penalty})
    return out


def measure(item,data,y,valid,cfg):
    cohort,rid,j=item
    raw,x,draws=data["raw"],data["adjusted"],data["draws"]
    base=top(raw)
    full=top(x)
    include=cohort=="long" or rid[:-1] not in cfg["subjects"]
    y=y*valid
    detail=dict(cohort=cohort,record=rid,block=j,valid=int(valid.sum()),actual=int(y.sum()),
                mu=float(x.sum()),fallback=int(data["fallback"]),holdout=int(include))
    band=None
    if include and valid.all() and not data["fallback"]:
        band={**detail,**bounds_summary(x.sum(),int(y.sum()),cfg)}
    rows,pairs=[],[]
    for pct in BUDGETS:
        k=N*pct//100
        rule=decision(raw,x,draws,k)
        mean=set(base[:k])
        for change in rule["pairs"]:
            a,b=change["incoming"],change["outgoing"]
            gap=float((draws[:,a]-draws[:,b]).mean())
            if gap>0:
                mean.remove(b)
                mean.add(a)
            if pct==10:
                pairs.append(dict(cohort=cohort,record=rid,block=j,**change,mean=gap,
                                  true_gain=int(y[a]-y[b]),both_valid=int(valid[a] and valid[b])))
        selections=(base[:k],full[:k],list(mean),rule["order"][:k])
        row=dict(**detail,budget=pct,proposed=len(rule["pairs"]),accepted=rule["accepted"])
        for name,chosen in zip(METHODS,selections,strict=True):
            require(len(set(chosen))==k,"Budget mismatch")
            row[name]=int(y[chosen].sum())
            row[name+"_swaps"]=len(set(chosen)-set(base[:k]))
        rows.append(row)
    return rows,pairs,band


def summarize(rows,band,pairs):
    report={}
    for pct in BUDGETS:
        part=[r for r in rows if r["budget"]==pct]
        freq=np.unique([r["record"] for r in part],return_inverse=True)[1]
        groups=int(freq.max())+1
        ix=np.random.default_rng(SEED).integers(groups,size=(10000,groups))
        def boot(num,den):
            a=np.bincount(freq,weights=num)[ix].sum(1)
            b=np.bincount(freq,weights=den)[ix].sum(1)
            ok=b>0
            return np.quantile(a[ok]/b[ok],[.025,.975]).tolist() if ok.any() else None
        y=np.array([r["actual"] for r in part])
        hits={m:np.array([r[m] for r in part]) for m in METHODS}
        lost={m:np.maximum(0,hits["cnn"]-v) for m,v in hits.items()}
        gain=lost["adaptive"]-lost["risk"]
        item=dict(groups=groups,blocks=len(part),valid=sum(r["valid"] for r in part),actual=y.sum(),
                  mean_loss_reduction=gain.mean(),ci=boot(gain,np.ones(len(part))),methods={})
        for m,v in hits.items():
            delta=v-hits["cnn"]
            item["methods"][m]=dict(covered=v.sum(),swaps=sum(r[m+"_swaps"] for r in part),
                lost=lost[m].sum(),gained=np.maximum(0,delta).sum(),worse=(delta<0).sum(),
                better=(delta>0).sum(),coverage=v.sum()/y.sum() if y.sum() else None,
                diff_vs_cnn=boot(delta,y),diff_vs_adaptive=boot(v-hits["adaptive"],y))
        report[str(pct)]=item
    report["intervals"]={"n":len(band)}
    for name in ("scaled","plain"):
        report["intervals"][name]={k:float(np.mean([r[name+"_"+k] for r in band]))
                                   for k in ("hit","width","score")}
    for status in (True,False):
        observed=[r["true_gain"] for r in pairs if r["accepted"]==status]
        report["accepted" if status else "rejected"]=dict(n=len(observed),net=sum(observed),
                positive=sum(v>0 for v in observed),negative=sum(v<0 for v in observed))
    return report


def score():
    stamp=read(LOCK)
    blocks=tasks()
    require(sources()==stamp["sources"] and inputs()==stamp["signals"]
            and sorted(key(i) for i in blocks)==sorted(stamp["records"]),"Source mismatch")
    cache={}
    for item in blocks:
        with np.load(RUN/(key(item)+".npz")) as z:
            cache[item]=dict(z)
        require(fingerprint(cache[item])==stamp["records"][key(item)],"Changed predictions")
    st.files(labels=True)
    long.files(labels=True)
    rows,pairs,bands=[],[],[]
    cfg=read(BUNDLE)
    for item,data in cache.items():
        y,valid=labels(item,data["primary"])
        summary,changes,band=measure(item,data,y,valid,cfg)
        rows.extend(summary)
        pairs.extend(changes)
        if band is not None:
            bands.append(band)
    combined={}
    for cohort in ("st","long"):
        combined[cohort]=summarize(*[[r for r in collection if r["cohort"]==cohort]
                                     for collection in (rows,bands,pairs)])
    table(RUN/"blocks.csv",rows)
    table(RUN/"changes.csv",pairs)
    table(RUN/"intervals.csv",bands)
    save_json(RUN/"summary.json",combined)
    save_json(RUN/"receipt.json",dict(utc=now(),lock=sha(LOCK),results={
              name:sha(RUN/name) for name in ("blocks.csv","changes.csv","intervals.csv","summary.json")}))
    print("Scored",len(blocks),len(bands))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["predict","score"])
    if parser.parse_args().stage=="predict":
        freeze()
    else:
        score()
