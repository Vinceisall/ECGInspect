"""EDB evaluation in separate prediction and scoring stages."""
import argparse
import json
from collections import defaultdict
from compare import contrast
from confirm import check_lock, fingerprint, now, require, save_json, sha, table
from study import inclusion, predict
from wave_data import RUN, ROOT, N, cache_path, np, targets
from wave_infer import MODEL_DIR, rates
from edb_fetch import files, person

LOCK = RUN / "prediction-lock.json"
PRED = RUN / "predictions"
METHODS = ("ratio","ratio_rr","fusion","pooled","markers","single","wave")
SEED = 20261228


def sources():
    check_lock()
    names = ["wave_features.py","wave_infer.py","wave_train.py","wave_data.py","wave_eval.py",
             "edb_fetch.py","wave/plan.md","wave/wave.json","wave/markers.json","wave/training.json",
             "wave/pooled.json","validation/protocol-lock.json","validation/model.json"]
    return {k:sha(ROOT/k) for k in names}


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def predict_all():
    require(not LOCK.exists(), "Existing lock. Use score to verify or use a fresh copy")
    PRED.mkdir(exist_ok=True, parents=True)
    config = sources()
    data = {}
    old = read(ROOT/"validation/model.json")["models"]["fusion"]
    pooled = read(MODEL_DIR/"pooled.json")
    for i,rid in enumerate(files(),1):
        with np.load(cache_path("edb",rid)) as z:
            x,f,p = z["channels"],z["features"],z["primary"]
            require("targets" not in z and len(f)==N, "Incorrect prediction inputs")
        base = rates(x)
        marks = rates(x,MODEL_DIR/"markers.json")
        x[:,0] *= -1
        wave = (base+rates(x))*.5
        ranks = np.unique(f[:,[1,2]],axis=0,return_inverse=True)[1].reshape(-1)
        arrays = dict(primary=p, ratio=f[:,1], ratio_rr=ranks, fusion=predict(old,f),
                      pooled=predict(pooled,f), markers=marks, single=base, wave=wave)
        np.savez(PRED/(rid+".npz"),**arrays)
        data[rid] = fingerprint(arrays)
        if i%15==0:
            print("Predicted",i,flush=True)
    require(sources()==config, "Sources changed during prediction")
    save_json(LOCK,dict(utc=now(),sources=config,records=data))
    print("Prediction lock",sha(LOCK))


def grouped(rows):
    people = defaultdict(lambda:[0.,0.])
    for row in rows:
        a = people[row["subject"],row["method"],int(row["budget"])]
        a[0] += float(row["errors"])
        a[1] += float(row["covered"])
    return [dict(subject=s,method=m,budget=b,errors=e,covered=c)
            for (s,m,b),(e,c) in sorted(people.items())]


def local_hits(values, truth):
    v = values.sum(axis=1)
    tied = (v==v.max(axis=1,keepdims=True))
    return float(((truth.sum(axis=1)*tied).sum(axis=1)/tied.sum(axis=1)).sum())


def score(download):
    stamp = read(LOCK)
    ids = files()
    require(sources()==stamp["sources"] and sorted(stamp["records"])==ids,"Source mismatch")
    cache = {}
    for rid in ids:
        with np.load(PRED/(rid+".npz")) as z:
            cache[rid] = dict(z)
        require(fingerprint(cache[rid])==stamp["records"][rid],"Prediction changed "+rid)
    require(files(labels=True,download=download)==ids,"Annotation mismatch")
    records, seconds = [], []
    for rid, pred in cache.items():
        y = targets("edb",rid,pred["primary"],N*3600)
        fn,fp = y.sum(axis=2).T
        e = fn+fp
        seconds.append(dict(record=rid,errors=int(e.sum()),oracle=int(y.sum(1).max(1).sum()),
                            **{m:local_hits(pred[m],y) for m in ("markers","single","wave")}))
        for m in METHODS:
            value=pred[m]
            s=value if value.ndim==1 else value.sum(axis=(1,2))
            for b in (5,10,20,30):
                w=inclusion(s,N*b//100)
                records.append(dict(record=rid,subject=person(rid),method=m,budget=b,errors=int(e.sum()),
                    covered=float(w@e),fn=int(fn.sum()),fp=int(fp.sum()),hit_fn=float(w@fn),
                    hit_fp=float(w@fp),agreement=int(e[pred["ratio"]==0].sum()),
                    agreement_covered=float(w@(e*(pred["ratio"]==0))),ceiling=int(np.sort(e)[-N*b//100:].sum())))
    people = grouped(records)
    comparisons = {m:contrast(people,seed=SEED,candidate="wave",baseline=m) for m in METHODS[:-1]}
    summary=[]
    for b in (5,10,20,30):
        for m in METHODS:
            part = [r for r in records if r["method"]==m and r["budget"]==b]
            a = {k:sum(r[k] for r in part) for k in list(part[0])[4:]}
            summary.append(dict(budget=b,method=m,coverage=a["covered"]/a["errors"],**a))
    out = RUN/"results"
    out.mkdir(exist_ok=True)
    table(out/"records.csv",records)
    table(out/"seconds.csv",seconds)
    table(out/"summary.csv",summary)
    save_json(out/"comparisons.json",comparisons)
    save_json(out/"receipt.json",dict(utc=now(),lock=sha(LOCK),results={n:sha(out/n) for n in
                ["records.csv","seconds.csv","summary.csv","comparisons.json"]}))
    print("Primary",comparisons["pooled"]["micro_delta"],comparisons["pooled"]["quantiles_025_975"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["predict","score"])
    parser.add_argument("--fetch-labels",action="store_true")
    args=parser.parse_args()
    if args.stage=="predict":
        predict_all()
    else:
        score(args.fetch_labels)
