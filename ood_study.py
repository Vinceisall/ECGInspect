"""Audit the frozen novel time slices and the noise stress pairs."""
from scipy.stats import rankdata
from confirm import BEATS, exclusions, evaluate_events, table
from deep_audit import gaps
from transfer_study import support
from ood_predict import (CHALLENGE, PART, NOISE, PUB, RUN, ROOT, LOCK, DATA, DIGEST, N, FS, BLOCK,
                         np, require, profile, st, long, wfdb, tasks, sources, inputs, read, key,
                         fingerprint, sha, now, save_json)

BUDGETS = (18,9,36,54)
METHODS = ("distance","deep","center","rough","diagonal","first")
SEED = 20270102


def order(scores, eligible):
    idx = np.flatnonzero(eligible)
    return idx[np.argsort(-scores[idx],kind="stable")]


def reserve(data, method):
    """Four slots for checking consensus-low predictions, 14 for the usual queue."""
    base = np.argsort(-data["average"],kind="stable")
    free = data["low"].copy()
    free[base[:14]] = False
    added = order(data[method],free)[:4]
    rest = base[14:][~np.isin(base[14:],added)]
    return np.r_[base[:14],added,rest][:18]


def reference(item, p):
    db,rid,j = item
    root,rate = (st.DATA,st.RATE) if db=="st" else (long.DATA,128) if db=="long" else (DATA,FS)
    ann = wfdb.rdann(str(root/rid),"atr",sampto=((j+1)*1800+60)*rate)
    ann.sample = np.rint(ann.sample.astype(float)*FS/rate).astype(int)
    start = j*BLOCK
    beats = np.array([s for s,t in zip(ann.sample,ann.symbol,strict=True) if t in BEATS],int)-start
    regions = [(max(0,a-start),min(b-start,BLOCK)) for a,b in exclusions(ann,start+BLOCK)
               if a<start+BLOCK and b>start]
    fn,fp = evaluate_events(beats,p,BLOCK,regions)
    return fn+fp, support(beats,regions), gaps(beats)


def divide(a,b):
    return float(a/b) if b else None


def paired(ids,delta,event):
    unique,ix = np.unique(ids,return_inverse=True)
    a,b = [np.bincount(ix,weights=x) for x in (delta,event)]
    draws = np.random.default_rng(SEED).integers(len(a),size=(10000,len(a)))
    den = b[draws].sum(1)
    ok = den>0
    samples = a[draws].sum(1)[ok]/den[ok]
    use = b<b.sum()
    leave = (a.sum()-a[use])/(b.sum()-b[use])
    return dict(delta=divide(a.sum(),b.sum()),groups=len(unique),event_groups=int((b>0).sum()),
                positive=int((a>0).sum()),negative=int((a<0).sum()),replicates=len(samples),
                ci=np.quantile(samples,[.025,.975]).tolist() if len(samples) else None,
                leave=[leave.min(),leave.max()] if len(leave) else None)


def auc(control, shifted):
    n = len(shifted)
    ranks = rankdata(np.r_[control,shifted])
    return float((ranks[-n:].sum()-n*(n+1)/2)/(n*len(control)))


def block(item,data,y,valid,span):
    cohort,rid,j = item
    low = data["low"]
    require(np.array_equal(low,np.max(data["members"],axis=0)<.5),"Invalid consensus")
    ranks = {m:order(data[m],low) for m in METHODS}
    queues = dict(base=np.argsort(-data["average"],kind="stable")[:18],
                  distance=reserve(data,"distance"),deep=reserve(data,"deep"))
    alarms = low & (data["distance"]>profile()["cut"]["distance"])
    rows = []
    for limit in (5,3,10):
        ok = valid & (span<=limit)
        actual = y*ok
        fail = low & (actual>0)
        for budget in BUDGETS:
            size = min(budget,int(low.sum()))
            row = dict(cohort=cohort,record=rid,block=j,limit=limit,budget=budget,
                       candidates=int(low.sum()),valid=int(ok.sum()),eligible=int((low&ok).sum()),
                       events=int(fail.sum()),severe=int((low & (actual>=2)).sum()),
                       errors=int(actual.sum()),missed=int(actual[low].sum()),slots=size,
                       alerts=int(alarms.sum()),flagged=int(fail[alarms].sum()))
            for m,idx in ranks.items():
                chosen = idx[:size]
                row[m] = int(fail[chosen].sum())
                row["severe_"+m] = int((actual[chosen]>=2).sum())
                row["errors_"+m] = int(actual[chosen].sum())
            row["random"] = size*row["events"]/max(1,row["candidates"])
            for m,q in queues.items():
                require(len(np.unique(q))==18,"Changed budget")
                row["queue_"+m] = int(actual[q].sum())
                row["shared_"+m] = int(fail[q].sum())
            rows.append(row)
    return rows


def summarize(rows):
    def col(k):
        return np.array([float(r[k]) for r in rows])
    totals = {k:int(col(k).sum()) for k in ("events","severe","valid","eligible","errors","missed",
                                            "candidates","slots","alerts","flagged")}
    ids = [r["record"] for r in rows]
    out = dict(**totals,blocks=len(rows),random=col("random").sum(),methods={},queues={})
    out["eligible_fraction"] = divide(out["eligible"],out["valid"])
    for m in METHODS:
        n = int(col(m).sum())
        out["methods"][m] = dict(hit=n,recall=divide(n,out["events"]),precision=divide(n,out["slots"]),
                                  severe=int(col("severe_"+m).sum()),errors=int(col("errors_"+m).sum()))
    for m in ("base","distance","deep"):
        out["queues"][m] = dict(errors=int(col("queue_"+m).sum()),shared=int(col("shared_"+m).sum()))
    for m in ("deep","center","rough"):
        out["vs_"+m] = paired(ids,col("distance")-col(m),col("events"))
    return out


def stress(cache):
    rows = []
    cuts = profile()["cut"]
    for rid in PART:
        control = cache["original",rid,0]
        for name in NOISE:
            shifted = cache[name,rid,0]
            for k in (*cuts,"deep"):
                a,b = control[k],shifted[k]
                rows.append(dict(record=rid,noise=name,method=k,auc=auc(a,b),
                           higher=float((b>a).mean()+.5*(b==a).mean()),
                           original=int((a>cuts[k]).sum()) if k in cuts else None,
                           shifted=int((b>cuts[k]).sum()) if k in cuts else None))
    return rows


def score():
    stamp = read(LOCK)
    items = tasks()
    require(stamp["sources"]==sources() and stamp["signals"]==inputs() and
            list(stamp["records"])==[key(i) for i in items],"Lock mismatch")
    cache = {}
    for item in items:
        with np.load(RUN/(key(item)+".npz")) as f:
            cache[item] = dict(f)
        require(fingerprint(cache[item])==stamp["records"][key(item)],"Prediction changed")
    st.files(labels=True)
    long.files(labels=True)
    for rid in PART:
        require(sha(DATA/(rid+".atr"))==DIGEST[rid+".atr"],"MIT annotation mismatch")
    pairs = stress(cache)
    rows = []
    for item,d in cache.items():
        rows.extend(block(item,d,*reference(item,d["primary"])))
    summary = {}
    for cohort in ("st","long",*CHALLENGE):
        summary[cohort] = {str(limit):{str(b):summarize([r for r in rows if r["cohort"]==cohort
                           and r["limit"]==limit and r["budget"]==b]) for b in BUDGETS}
                           for limit in (5,3,10)}
    table(RUN/"blocks.csv",rows)
    table(RUN/"stress.csv",pairs)
    save_json(RUN/"summary.json",summary)
    save_json(RUN/"receipt.json",dict(utc=now(),lock=sha(LOCK),scorer=sha(ROOT/"ood_study.py"),
              results={n:sha(RUN/n) for n in ("blocks.csv","stress.csv","summary.json")}))
    print("Scored",len(items),"blocks")


if __name__=="__main__":
    score()
