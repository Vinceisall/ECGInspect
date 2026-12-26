"""Frozen holdout evaluation. See validation/plan.md for the pre-specified analysis."""
import argparse
import csv
import hashlib
import json
import os
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from importlib.metadata import version

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd
pd.options.future.infer_string = False
import wfdb
from wfdb import processing

from prepare import (ROOT, DATA, CACHE, SPLIT, BEATS, FEATURES, N, FS, STEP, check_split,
                     count, features, subject, unmatched, verified)
from study import evaluate, inclusion, MODELS
from batch import select, POLICIES, SEED
from compare import contrast

V = ROOT/"validation"
RUN = ROOT/"runtime"/"holdout"
LOCK = V/"protocol-lock.json"
PLOCK = V/"prediction-lock.json"
MODEL = V/"model.json"
PART = sorted(SPLIT["test"])
SOURCES = ["confirm.py","prepare.py","study.py","batch.py","round2.py","local_rr.py","compare.py",
           "requirements-lock.txt","split.json","checksums.txt","validation/plan.md","validation/model.json"]
PACKAGES = ("numpy","scipy","wfdb","pandas")


def require(test, message):
    if not test:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def save_json(path,content):
    path.write_text(json.dumps(content,ensure_ascii=False,indent=2,allow_nan=False,
                               default=lambda x:x.item())+"\n", encoding="utf-8",newline="\n")


def table(path,rows):
    with path.open("w",newline="",encoding="utf-8") as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def environment():
    return dict(python=platform.python_version(),**{k:version(k) for k in PACKAGES})


def check_sources():
    check_split()
    require(len(PART)==len(set(map(subject,PART)))==20,"Expected 20 different test subjects")
    obj=json.loads(MODEL.read_text(encoding="utf-8"))
    require(obj["training_records"]==SPLIT["dev"] and obj["columns"]==MODELS
            and obj["features"]==FEATURES,"Model, split or feature mismatch")
    return {file:sha(ROOT/file) for file in SOURCES}


def freeze():
    require(not any(p.exists() for p in (LOCK,PLOCK,MODEL,V/"first")),"Already frozen")
    for rid in PART:
        require(not any((DATA/(rid+e)).exists() for e in (".hea",".dat",".atr"))
                and not (CACHE/(rid+".npz")).exists(),"Test data already present")
    from study import read_set,train
    saved=(ROOT/"results"/"dev_model.json").read_bytes()
    models=json.loads(saved)["models"]
    fitted=train(read_set(SPLIT["dev"]))
    for name,params in fitted.items():
        for field,values in params.items():
            np.testing.assert_allclose(values,models[name][field],rtol=1e-7,atol=1e-10)
    MODEL.write_bytes(saved)
    save_json(LOCK,dict(utc=now(),environment=environment(),test=PART,
                        development_refit=True,files=check_sources()))
    print("Protocol",sha(LOCK))


def check_lock():
    frozen=json.loads(LOCK.read_text(encoding="utf-8"))
    require(frozen["files"]==check_sources() and frozen["test"]==PART,"Frozen sources differ")
    for package in PACKAGES:
        require(frozen["environment"][package]==version(package),"Package differs: "+package)
    if PLOCK.exists():
        require(json.loads(PLOCK.read_text())["protocol"]==sha(LOCK),"Wrong protocol lock")


def fetch(labels):
    if labels:
        verify_predictions()
    DATA.mkdir(exist_ok=True)
    def retrieve(filename):
        for attempt in range(4):
            try:
                verified(filename)
                return filename
            except (OSError,ValueError):
                if attempt==3:
                    raise
                time.sleep(2**attempt)
    names=[rid+ext for rid in PART for ext in ((".atr",) if labels else (".hea",".dat"))]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,name in enumerate(pool.map(retrieve,names),1):
            print(f"{i}/{len(names)} verified {name}",flush=True)


def check_local(rid,ext):
    file=DATA/(rid+ext)
    require(file.is_file(),"Missing input "+file.name)
    verified(file.name)


def detect(rid):
    for ext in (".hea",".dat"):
        check_local(rid,ext)
    rec=wfdb.rdrecord(str(DATA/rid),channels=[0])
    x=rec.p_signal[:,0]
    require(rec.fs==FS and N*STEP<=len(x)<(N+1)*STEP and np.isfinite(x).all(),"Unexpected input "+rid)
    p=processing.xqrs_detect(x,FS,verbose=False)
    q=processing.gqrs_detect(sig=x,fs=FS)
    return dict(x=features(x,p,q),primary=p,secondary=q,length=np.array(len(x)),
                lead=np.array(rec.sig_name[0]))


def fingerprint(arrays):
    digest=hashlib.sha256()
    for k in sorted(arrays):
        a=arrays[k]
        digest.update(str((k,a.dtype.str,a.shape)).encode())
        digest.update(a.tobytes())
    return digest.hexdigest()


def scores(rid,arrays,models):
    # No annotation is used to produce the score columns.
    x=arrays["x"]
    columns=dict(random=np.zeros(N),rr=x[:,2],disagreement=x[:,0],ratio=x[:,1])
    from study import predict
    columns.update({k:predict(models[k],x[:,cols]) for k,cols in MODELS.items()})
    require(all(np.isfinite(v).all() for v in columns.values()),"Invalid scores")
    return [dict(record=rid,lead=str(arrays["lead"]),start_s=10*i,
                 **{k:v[i] for k,v in columns.items()}) for i in range(N)]


def predict_all():
    from unittest.mock import patch
    if not PLOCK.exists():
        require(not any((DATA/(rid+".atr")).exists() for rid in PART),"Test references present")
    RUN.mkdir(exist_ok=True,parents=True)
    models=json.loads(MODEL.read_text())["models"]
    hashes,rows={},[]
    with patch("wfdb.rdann",side_effect=RuntimeError("No annotation access at prediction")):
        for rid in PART:
            arrays=detect(rid)
            hashes[rid]=fingerprint(arrays)
            np.savez(RUN/(rid+".npz"),**arrays)
            rows.extend(scores(rid,arrays,models))
            print("Scored",rid,flush=True)
    table(RUN/"scores.csv",rows)
    if not PLOCK.exists():
        save_json(PLOCK,dict(utc=now(),protocol=sha(LOCK),windows=len(rows),
                             scores=sha(RUN/"scores.csv"),arrays=hashes))
    verify_predictions()
    print("Scores",sha(RUN/"scores.csv"))


def verify_predictions():
    info=json.loads(PLOCK.read_text())
    require(info["protocol"]==sha(LOCK) and info["scores"]==sha(RUN/"scores.csv")
            and info["windows"]==len(PART)*N,"Prediction mismatch")
    for rid in PART:
        with np.load(RUN/(rid+".npz")) as data:
            require(fingerprint(data)==info["arrays"][rid],"Detector output changed: "+rid)


def exclusions(ann,length):
    """Union of ventricular flutter/fibrillation and both channels unreadable."""
    vf=noise=False
    start=None
    regions=[]
    for pos,symbol,subtype in zip(ann.sample,ann.symbol,ann.subtype,strict=True):
        pos=int(pos)
        if symbol=="[":
            vf=True
        elif symbol=="]":
            vf=False
        elif symbol=="~":
            noise=(int(subtype)&0x30)==0x30
        else:
            continue
        if vf or noise:
            if start is None:
                start=pos
        elif start is not None:
            if pos>start:
                regions.append((start,pos))
            start=None
    if start is not None and start<length:
        regions.append((start,length))
    return regions


def evaluate_events(ref,primary,length,regions):
    fn=np.zeros(N,dtype=int)
    fp=np.zeros(N,dtype=int)
    start=0
    for end,resume in [*regions,(length,length)]:
        require(start<=end<=resume<=length,"Unordered exclusion intervals")
        def part(v):
            return v[(v>=start)&(v<end)]
        a,b=unmatched(part(ref),part(primary))
        fn+=count(a)
        fp+=count(b)
        start=resume
    return fn,fp


def outcomes():
    main,raw,audit={},{},[]
    for rid in PART:
        check_local(rid,".atr")
        ann=wfdb.rdann(str(DATA/rid),"atr")
        ref=np.array([s for s,t in zip(ann.sample,ann.symbol) if t in BEATS],dtype=int)
        with np.load(RUN/(rid+".npz")) as data:
            x,p,n,lead=data["x"],data["primary"],int(data["length"]),str(data["lead"])
        blocked=exclusions(ann,n)
        fn,fp=evaluate_events(ref,p,n,blocked)
        a,b=evaluate_events(ref,p,n,[])
        main[rid]=(x,fn,fp,lead)
        raw[rid]=(x,a,b,lead)
        audit.append(dict(record=rid,lead=lead,blocked_samples=sum(max(0,min(t,N*STEP)-s) for s,t in blocked),
            intervals=json.dumps(blocked),fn=fn.sum(),fp=fp.sum(),raw_fn=a.sum(),raw_fp=b.sum(),
            ceiling18=int(np.sort(fn+fp)[-18:].sum())))
    return main,raw,audit


def strata(data,windows):
    rows=[]
    for rid,(x,fn,fp,_) in data.items():
        group=[w for w in windows if w["record"]==rid]
        for method in ("fusion","ratio"):
            w=inclusion([r[method] for r in group],18)
            for label,mask in (("agreement",x[:,0]==0),("disagreement",x[:,0]>0)):
                rows.append(dict(record=rid,method=method,stratum=label,windows=mask.sum(),
                    errors=(fn+fp)[mask].sum(),selected=w@mask,covered=w@((fn+fp)*mask)))
    return rows


def grouped(data,windows):
    details,summary=[],[]
    by_id={r:[w for w in windows if w["record"]==r] for r in data}
    require(len(data)==20 and len(set(map(subject,data)))==20 and
            all(len(v)==N for v in by_id.values()),"Missing windows or duplicated subject")
    for seed in range(SEED,SEED+30):
        rows=[]
        for group,ids in enumerate(np.array_split(np.random.default_rng(seed).permutation(sorted(data)),4),1):
            tie=np.random.default_rng([seed,group]).random((len(ids),N))
            errors=np.vstack([data[r][1]+data[r][2] for r in ids])
            for method in ("fusion","ratio"):
                v=np.array([[w[method] for w in by_id[r]] for r in ids])
                for policy in POLICIES:
                    chosen=select(v,tie,policy)
                    require(chosen.sum()==90,"Quota mismatch")
                    for rid,m,e in zip(ids,chosen,errors):
                        rows.append(dict(seed=seed,batch=group,record=str(rid),method=method,
                            policy=policy,selected=int(m.sum()),errors=int(e.sum()),covered=int(e[m].sum()),
                            indices=" ".join(map(str,np.flatnonzero(m)))))
        if seed==SEED:
            details=rows
        for method in ("fusion","ratio"):
            fixed={r["record"]:r["covered"] for r in rows if r["method"]==method and r["policy"]=="fixed"}
            for policy in POLICIES:
                t=[r for r in rows if r["method"]==method and r["policy"]==policy]
                diffs=[r["covered"]-fixed[r["record"]] for r in t if r["errors"]]
                summary.append(dict(seed=seed,method=method,policy=policy,
                    selected=sum(r["selected"] for r in t),covered=sum(r["covered"] for r in t),
                    errors=sum(r["errors"] for r in t),unassigned=sum(r["selected"]==0 for r in t),
                    better=sum(d>0 for d in diffs),same=diffs.count(0),worse=sum(d<0 for d in diffs)))
    return details,summary


def run(replay):
    verify_predictions()
    target=(RUN/"replay") if replay else (V/"first")
    if not replay:
        require(not target.exists(),"First results already exist. Use replay.")
    models=json.loads(MODEL.read_text())["models"]
    main,raw,audit=outcomes()
    result=evaluate(main,frozen=models)
    with (RUN/"scores.csv").open(encoding="utf-8") as file:
        locked=list(csv.DictReader(file))
    for expected,actual in zip(locked,result["windows"],strict=True):
        for k,v in expected.items():
            require(str(actual[k])==v,"Prediction differs from locked score")
    alt=evaluate(raw,frozen=models)
    comparison=contrast(result["subjects"])
    raw_comparison=contrast(alt["subjects"])
    details,summary=grouped(main,result["windows"])
    impact=[]
    changes=comparison["change_in_expected_errors"]
    total=sum(changes.values())
    errors=sum(int(r["fn"]+r["fp"]) for r in audit)
    for sid,change in changes.items():
        n=errors-sum(int(row["fn"]+row["fp"]) for row in audit if subject(row["record"])==sid)
        impact.append(dict(omitted=sid,remaining_errors=n,delta=(total-change)/n if n else None))
    target.mkdir(parents=True,exist_ok=replay)
    for key,rows in dict(**result,audit=audit,unmasked_metrics=alt["metrics"],
                         influence=impact,strata=strata(main,result["windows"]),
                         batch_records=details,batch_rounds=summary).items():
        table(target/(key+".csv"),rows)
    save_json(target/"comparison.json",dict(primary=comparison,unmasked=raw_comparison))
    hashes={p.name:sha(p) for p in sorted(target.iterdir()) if p.is_file() and p.name!="receipt.json"}
    if replay:
        original=json.loads((V/"first"/"receipt.json").read_text())
        require(original["files"]==hashes and original["predictions"]==sha(PLOCK),"Results differ")
        print("All result tables reproduced")
    else:
        save_json(target/"receipt.json",dict(utc=now(),predictions=sha(PLOCK),files=hashes))
    print("Errors",errors,"paired delta",comparison["micro_delta"],comparison["quantiles_025_975"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("freeze","fetch-signals","predict","fetch-labels","score","replay"))
    action=parser.parse_args().action
    if action=="freeze":
        freeze()
    else:
        check_lock()
        if action.startswith("fetch-"):
            fetch(action=="fetch-labels")
        elif action=="predict":
            predict_all()
        else:
            run(action=="replay")

