"""Primary endpoint: pooled actual errors captured with 18 slots per record."""
from rank_later_predict import LOCK, RUN, START, ARMS, SEEDS, signals, read, sources, inputs, sha, now, save_json
from rank_later_input import edb, st, wfdb, np, require, fingerprint, FS, STEP, N
from robust_study import BEATS, exclusions, evaluate_events, support, gaps, paired, order, table

METHODS = (*ARMS,"ratio")
BUDGETS = (9,18,36)
BLOCK = N*STEP


def reference(db,rid):
    root = edb.DATA if db=="edb" else st.src.DATA
    start = START[db]*BLOCK
    ann = wfdb.rdann(str(root/rid),"atr",sampto=(7200 if db=="edb" else 1800*START[db]+1860)*250)
    ann.sample = np.rint(ann.sample.astype(float)*FS/250).astype(int)
    beats = np.array([s for s,t in zip(ann.sample,ann.symbol,strict=True) if t in BEATS],int)-start
    regions = [(max(0,l-start),min(BLOCK,r-start)) for l,r in exclusions(ann,start+BLOCK)
               if l<start+BLOCK and r>start]
    return beats,regions,support(beats,regions)&(gaps(beats)<=5)


def measure(db,rid,d,ref):
    beats,regions,valid = ref
    fn,fp = evaluate_events(beats,d["primary"],BLOCK,regions)
    y = (fn+fp)*valid
    ranks = {m:order(d[m]) for m in METHODS}
    ranks["oracle"] = order(y)
    rows = []
    for k in BUDGETS:
        row = dict(db=db,record=rid,person=edb.person(rid) if db=="edb" else rid[:-1],
                   budget=k,valid=int(valid.sum()),events=int(y.sum()),affected=int((y>0).sum()))
        base = ranks["previous"][:k]
        for m,indices in ranks.items():
            selected = indices[:k]
            added = np.setdiff1d(selected,base)
            removed = np.setdiff1d(base,selected)
            row[m] = int(y[selected].sum())
            row[m+"_entered"] = int(y[added].sum())
            row[m+"_left"] = int(y[removed].sum())
            row[m+"_swaps"] = len(added)
            row[m+"_invalid"] = int((~valid[selected]).sum())
            row[m+"_fn"] = int((fn*valid)[selected].sum())
            require(len(removed)==len(added) and row[m]-row["previous"]==
                    row[m+"_entered"]-row[m+"_left"],"Non-conserving swap")
            if m in ARMS:
                for seed,v in zip(SEEDS,d[m+"_seed"],strict=True):
                    row[f"{m}_{seed}"] = int(y[order(v)[:k]].sum())
        rows.append(row)
    return rows


def summarize(rows):
    col = lambda k:np.array([int(r[k]) for r in rows])
    total = lambda k:int(col(k).sum())
    out = {k:total(k) for k in ("events","valid","affected","oracle")}
    out.update(records=len(rows),slots=total("budget"),methods={})
    for m in METHODS:
        v = {k:total(m+"_"+k) for k in ("entered","left","swaps","invalid","fn")}
        v.update(hits=total(m),regret=out["oracle"]-total(m))
        if m in ARMS:
            v["seeds"] = [total(f"{m}_{s}") for s in SEEDS]
        v["paired"] = paired(rows,col(m)-col("previous"),col("events"))
        if m=="ftpure":
            v["vs_count"] = paired(rows,col(m)-col("ftcount"),col("events"))
        out["methods"][m] = v
    return out


def analyze(rows):
    return {db:{str(k):summarize([r for r in rows if db in ("all",r["db"]) and int(r["budget"])==k])
                for k in BUDGETS} for db in ("all",*START)}


def audit(rows,links):
    out = {}
    for action in ("linked","excluded"):
        corrected = []
        for r in rows:
            if r["record"] in links:
                if action=="excluded":
                    continue
                person = edb.person(links[r["record"]])
            else:
                person = r["person"]
            corrected.append(dict(r,person=person,db="pooled"))
        out[action] = {str(k):summarize([r for r in corrected if int(r["budget"])==k]) for k in BUDGETS}
    return out


def main():
    from rank_overlap import mapping
    lock = read(LOCK)
    files = inputs()
    ids = [(db,r) for db,item in files.items() for r in item["records"]]
    require(lock["inputs"]==files and sources()==lock["sources"] and
            list(lock["records"])==[r for db,r in ids],"Provenance mismatch")
    cache = {}
    for db,r in ids:
        with np.load(RUN/f"pred-{r}.npz") as z:
            cache[r] = dict(z)
        require(fingerprint(cache[r])==lock["records"][r],"Wrong predictions")
    edb.files(labels=True)
    st.src.files(labels=True)
    rows = []
    for db,rid in ids:
        rows.extend(measure(db,rid,cache[rid],reference(db,rid)))
    table(RUN/"records.csv",rows)
    report = analyze(rows)
    links = mapping()
    report.update(audit(rows,links))
    save_json(RUN/"summary.json",dict(utc=now(),lock=sha(LOCK),table=sha(RUN/"records.csv"),links=links,results=report))
    for db,v in report.items():
        print(db,v["18"]["events"],{m:w["hits"] for m,w in v["18"]["methods"].items()})


if __name__=="__main__":
    main()
