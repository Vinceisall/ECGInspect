"""Predefined comparisons for event cost. Cluster dependent half-hours together."""
from functools import lru_cache
import numpy as np
from cost_fetch import CONFIG, source
from cost_input import verify, catalog
from cost_model import ROOT, RUN, PUB, SEEDS, MODELS, THRESHOLD
from cost_predict import LOCK, sources
from robust_study import support, gaps, order, paired
from confirm import BEATS, FS, N, STEP, wfdb, sha, save_json, fingerprint, require, now
from confirm import exclusions, evaluate_events, table
from transfer_study import read

BUDGETS = (9,18,36)
BLOCK = N*STEP


@lru_cache(maxsize=2)
def annotations(db,rid):
    first,n,hz = CONFIG[db]
    ann = wfdb.rdann(str(source(db).DATA/rid),"atr",sampto=((first+n)*1800+60)*hz)
    ann.sample = np.rint(ann.sample.astype(float)*FS/hz).astype(int)
    beats = np.array([v for v,t in zip(ann.sample,ann.symbol,strict=True) if t in BEATS],int)
    return beats,exclusions(ann,(first+n)*BLOCK)


def reference(db,rid,block):
    beats,excluded = annotations(db,rid)
    start = block*BLOCK
    a,b = np.searchsorted(beats,[start,start+BLOCK])
    ref = beats[max(0,a-1):b+1]-start
    regions = [(max(0,l-start),min(BLOCK,r-start)) for l,r in excluded
               if l<start+BLOCK and r>start]
    return ref,regions,support(ref,regions)&(gaps(ref)<=5)


def measure(db,rid,block,d,ref):
    beats,regions,valid = ref
    fn,fp = evaluate_events(beats,d["primary"],BLOCK,regions)
    y = (fn+fp)*valid
    ranks = {m:order(d[m].mean(0)) for m in MODELS}
    seeds = {m:[order(scores) for scores in d[m]] for m in MODELS}
    rows = []
    for k in BUDGETS:
        row = dict(db=db,record=rid,person=rid[:-1] if db=="st" else rid,
                   minute=block*30,budget=k,events=int(y.sum()),valid=int(valid.sum()),
                   oracle=int(y[order(y)[:k]].sum()))
        base = ranks["equal"][:k]
        for m,idx in ranks.items():
            sel = idx[:k]
            plus,minus = np.setdiff1d(sel,base),np.setdiff1d(base,sel)
            row[m] = int(y[sel].sum())
            row[m+"_fn"] = int((fn*valid)[sel].sum())
            row[m+"_invalid"] = int((~valid)[sel].sum())
            row[m+"_swaps"] = len(plus)
            row[m+"_entered"] = int(y[plus].sum())
            row[m+"_left"] = int(y[minus].sum())
            require(len(plus)==len(minus) and row[m]-row["equal"]==
                    row[m+"_entered"]-row[m+"_left"],"Unbalanced replacement")
            for seed,ix in zip(SEEDS,seeds[m],strict=True):
                row[f"{m}_{seed}"] = int(y[ix[:k]].sum())
        rows.append(row)
    return rows


def cluster_metrics(rows,diff,counts):
    v = paired(rows,diff,counts)
    totals = {}
    for row,a,b in zip(rows,diff,counts,strict=True):
        key = row["person"]
        x,y = totals.get(key,(0,0))
        totals[key] = (x+int(a),y+int(b))
    rates = [x/y for x,y in totals.values() if y]
    v["macro"] = float(np.mean(rates)) if rates else None
    v["clusters"] = {k:list(t) for k,t in sorted(totals.items()) if t[0]}
    return v


def summarize(rows):
    def col(name):
        return np.array([int(r[name]) for r in rows],dtype=int)
    def total(name):
        return int(col(name).sum())
    report = {n:total(n) for n in ("events","valid","oracle")}
    report.update(blocks=len(rows),slots=total("budget"),methods={})
    for m in MODELS:
        v = {s:total(m+"_"+s) for s in ("entered","left","invalid","swaps","fn")}
        v.update(hits=total(m),gap=report["oracle"]-total(m),
                 seeds=[total(f"{m}_{i}") for i in SEEDS],
                 paired=cluster_metrics(rows,col(m)-col("equal"),col("events")))
        if m=="linear":
            for b in ("base","count"):
                v["vs_"+b] = paired(rows,col(m)-col(b),col("events"))
        report["methods"][m] = v
    return report


def analyze(rows):
    out = {}
    for db in CONFIG:
        out[db] = {}
        for k in BUDGETS:
            block = [r for r in rows if r["db"]==db and int(r["budget"])==k]
            require(len(block)==CONFIG[db][1]*(80 if db=="st" else 84),"Unexpected block count")
            groups = dict(all=block,dense=[r for r in block if int(r["events"])>=THRESHOLD],
                          other=[r for r in block if int(r["events"])<THRESHOLD])
            out[db][str(k)] = {g:summarize(v) if v else None for g,v in groups.items()}
    return out


def decision(result):
    checks = {}
    for db in CONFIG:
        r = result[db]["18"]
        m = r["all"]["methods"]
        p = m["linear"]["paired"]
        checks[db] = dict(positive=bool(p["delta"] is not None and p["delta"]>0),
                          leave=bool(p["leave"] and p["leave"][0]>0),
                          stronger=m["linear"]["hits"]>max(m[b]["hits"] for b in ("count","base")),
                          other=bool(r["other"] and r["other"]["methods"]["linear"]["hits"]>=
                                     r["other"]["methods"]["equal"]["hits"]))
        if db=="st":
            checks[db]["interval"] = bool(p["ci"] and p["ci"][0]>0)
    return dict(checks=checks,eligible=all(all(d.values()) for d in checks.values()))


def main():
    lock = read(LOCK)
    inputs = {db:verify(db) for db in CONFIG}
    require(inputs==lock["inputs"] and sources()==lock["sources"],"Source mismatch")
    tasks = [(db,r,b,k) for db,d in inputs.items() for r,b,k in catalog(db,d["signals"])]
    require(len(set(k for db,r,b,k in tasks))==len(tasks)==len(lock["records"]),"Invalid cohort")
    verified = {}
    for db,r,b,k in tasks:
        with np.load(RUN/f"pred-{k}.npz") as z:
            d = dict(z)
        require(fingerprint(d)==lock["records"][k],"Changed predictions")
        verified[k] = d
    for db in CONFIG:
        source(db).files(labels=True)
    labels = {db:{r:sha(source(db).DATA/(r+".atr")) for r in d["signals"]} for db,d in inputs.items()}
    rows = []
    for db,r,b,k in tasks:
        rows.extend(measure(db,r,b,verified[k],reference(db,r,b)))
    table(RUN/"records.csv",rows)
    result = analyze(rows)
    save_json(RUN/"summary.json",dict(utc=now(),lock=sha(LOCK),table=sha(RUN/"records.csv"),
              threshold=THRESHOLD,labels=labels,decision=decision(result),results=result))
    for db,o in result.items():
        print(db,o["18"]["all"]["events"],{m:v["hits"] for m,v in o["18"]["all"]["methods"].items()})
    print(decision(result))


if __name__=="__main__":
    main()
