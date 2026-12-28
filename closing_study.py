"""Single frozen check of review quotas using four-record paired batches."""
import argparse
from closing_input import RUN, PUB, ROOT, LOCK, signals, sources, CONFIG, np, require, save_json, sha, fingerprint
from closing_fetch import source
from joint_planner import joint, MODEL
from cost_study import support, gaps, exclusions, evaluate_events, BLOCK, BEATS, FS, wfdb
from confirm import table, now
from transfer_study import read

METHODS = ("fixed","bounded","protected")


def frozen():
    result = {}
    raw = {}
    for db in CONFIG:
        d = read(RUN/f"{db}.json")
        require(d["signals"]==signals(db) and d["sources"]==sources(),"Source mismatch")
        require(sorted(d["records"])==sorted(d["signals"]),"Wrong cohort")
        result[db] = d
        for rid,h in d["records"].items():
            with np.load(RUN/f"{db}-{rid}.npz") as z:
                item = dict(z)
            require(fingerprint(item)==h,"Prediction changed")
            raw[rid] = item
    manifest = {f:sha(ROOT/f) for f in ("closing_study.py","cost_study.py","transfer_study.py","deep_audit.py")}
    return dict(inputs=result,scoring=manifest),raw


def selection(ids,raw):
    result = {}
    for number,group in enumerate(np.random.default_rng(7710).permutation(sorted(ids)).reshape(-1,4),1):
        group = sorted(group.tolist())
        records = [dict(id=i,name=r,known=None,states={},model=MODEL,
                        segments=[dict(index=j) for j in range(180)]) for i,r in enumerate(group)]
        plan,queues = joint(records,72,{i:raw[r]["score"] for i,r in enumerate(group)})
        for i,r in enumerate(group):
            result[r] = dict(batch=number,loss=plan["rows"][i]["donated_score"],
                             **{m:[x["index"] for x in queues[m] if x["record_id"]==i] for m in METHODS})
    return result


def truth(db,rid,primary):
    start,n,hz = CONFIG[db]
    begin = start*BLOCK
    ann = wfdb.rdann(str(source(db).DATA/rid),"atr",sampto=((start+1)*1800+60)*hz)
    ann.sample = np.rint(ann.sample.astype(float)*FS/hz).astype(int)
    beats = np.array([v for v,t in zip(ann.sample,ann.symbol,strict=True) if t in BEATS],int)-begin
    regions = [(max(0,l-begin),min(BLOCK,r-begin)) for l,r in exclusions(ann,begin+BLOCK)
               if l<begin+BLOCK and r>begin]
    valid = support(beats,regions)&(gaps(beats)<=5)
    fn,fp = evaluate_events(beats,primary,BLOCK,regions)
    return valid,(fn+fp)*valid


def summary(rows):
    col = lambda name:np.array([int(r[name]) for r in rows])
    keys = col("batch")
    ids = sorted(set(keys.tolist()))
    require(all((keys==j).sum()==4 for j in ids),"Broken cluster")
    aggregate = lambda a:np.array([a[keys==j].sum() for j in ids])
    events = aggregate(col("events"))
    rng = np.random.default_rng(7711)
    draws = rng.integers(0,len(ids),size=(10000,len(ids)))
    totals = events[draws].sum(1)
    out = dict(records=len(rows),batches=len(ids),events=int(events.sum()),valid=int(col("valid").sum()),
               slots=18*len(rows),methods={})
    for m in METHODS:
        require(np.all(aggregate(col(m+"_n"))==72),"Wrong quota")
        diff = col(m)-col("fixed")
        batch = aggregate(diff)
        ok = events<events.sum()
        leave = (diff.sum()-batch[ok])/(events.sum()-events[ok])
        ratios = batch[draws].sum(1)[totals>0]/totals[totals>0]
        out["methods"][m] = dict(hits=int(col(m).sum()),delta=int(diff.sum()),up=int((diff>0).sum()),
             down=int((diff<0).sum()),worst=int(diff.min()),lost=int((-diff).clip(0).sum()),
             invalid=int(col(m+"_invalid").sum()),reps=len(ratios),
             ci=np.quantile(ratios,[.025,.975]).tolist() if len(ratios) else None,
             leave=[float(leave.min()),float(leave.max())] if len(leave) else None)
    return out


def main(stage):
    stamp,raw = frozen()
    queues = {db:selection(d["records"],raw) for db,d in stamp["inputs"].items()}
    if stage=="predict":
        require(not LOCK.exists(),"Already sealed")
        save_json(LOCK,dict(utc=now(),stamp=stamp,queues=queues))
        print(sha(LOCK))
        return
    lock = read(LOCK)
    require(lock["stamp"]==stamp and lock["queues"]==queues,"Lock mismatch")
    results,labels,allrows = {},{},[]
    for db,group in queues.items():
        source(db).files(labels=True)
        rows = []
        labels[db] = {rid:sha(source(db).DATA/(rid+".atr")) for rid in group}
        for rid,q in group.items():
            valid,y = truth(db,rid,raw[rid]["primary"])
            r = dict(db=db,batch=q["batch"],record=rid,events=int(y.sum()),valid=int(valid.sum()),
                     score_given_up=q["loss"])
            for m in METHODS:
                ix = q[m]
                r[m] = int(y[ix].sum())
                r[m+"_n"] = len(ix)
                r[m+"_invalid"] = int((~valid[ix]).sum())
            rows.append(r)
        allrows.extend(rows)
        results[db] = summary(rows)
        print(db,results[db],flush=True)
    table(RUN/"records.csv",allrows)
    save_json(RUN/"results.json",dict(utc=now(),lock=sha(LOCK),labels=labels,results=results,
              table=sha(RUN/"records.csv")))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=["predict","score"])
    main(parser.parse_args().stage)
