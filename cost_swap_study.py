"""Additional swap comparisons on exactly the same inputs and hard budgets."""
import csv
import numpy as np
from cost_study import (RUN, LOCK, THRESHOLD, SEEDS, CONFIG, BUDGETS, BLOCK, table, reference, source,
                        order, cluster_metrics, evaluate_events, read, save_json, require, sha, now, fingerprint)
from cost_swap import EXTRA, SWAP, stamps

ARMS = ("count","uniform","swap")


def audit(group):
    def col(key):
        return np.array([int(r[key]) for r in group])
    def total(key):
        return int(col(key).sum())
    result = dict(blocks=len(group),events=total("events"),oracle=total("oracle"),methods={})
    for m in ARMS:
        v = {s:total(m+"_"+s) for s in ("fn","invalid","swaps","entered","left")}
        v.update(hits=total(m),gap=total("oracle")-total(m),seeds=[total(f"{m}_{s}") for s in SEEDS],
                 paired=cluster_metrics(group,col(m)-col("count"),col("events")))
        if m=="swap":
            v["vs_uniform"] = cluster_metrics(group,col(m)-col("uniform"),col("events"))
        result["methods"][m] = v
    return result


def analyze(rows):
    result = {}
    for db in CONFIG:
        result[db] = {}
        for k in BUDGETS:
            chosen = [r for r in rows if r["db"]==db and int(r["budget"])==k]
            split = dict(all=chosen,dense=[r for r in chosen if int(r["events"])>=THRESHOLD],
                         other=[r for r in chosen if int(r["events"])<THRESHOLD])
            result[db][str(k)] = {g:audit(v) if v else None for g,v in split.items()}
    return result


def evaluate(db,rid,block,d):
    beats,regions,valid = reference(db,rid,block)
    fn,fp = evaluate_events(beats,d["primary"],BLOCK,regions)
    y = (fn+fp)*valid
    ranks = {m:order(d[m].mean(0)) for m in ARMS}
    for k in BUDGETS:
        row = dict(db=db,record=rid,person=rid[:-1] if db=="st" else rid,minute=block*30,
                   budget=k,events=int(y.sum()),valid=int(valid.sum()),oracle=int(y[order(y)[:k]].sum()))
        base = ranks["count"][:k]
        for m in ARMS:
            indices = ranks[m][:k]
            add,loss = np.setdiff1d(indices,base),np.setdiff1d(base,indices)
            row[m] = int(y[indices].sum())
            row[m+"_fn"] = int((fn*valid)[indices].sum())
            row[m+"_invalid"] = int((~valid)[indices].sum())
            row[m+"_entered"] = int(y[add].sum())
            row[m+"_left"] = int(y[loss].sum())
            row[m+"_swaps"] = len(add)
            require(row[m]-row["count"]==row[m+"_entered"]-row[m+"_left"],"Unbalanced swap")
            for seed,scores in zip(SEEDS,d[m],strict=True):
                row[f"{m}_{seed}"] = int(y[order(scores)[:k]].sum())
        yield row


def main():
    swap,main_lock,report = read(SWAP),read(LOCK),read(RUN/"summary.json")
    require(stamps()==swap["sources"] and report["lock"]==sha(LOCK) and
            report["table"]==sha(RUN/"records.csv"),"Trial mismatch")
    require(main_lock["records"].keys()==swap["records"].keys(),"Cohort drift")
    for db in CONFIG:
        path = RUN/f"{db}.json"
        require(swap["inputs"][db]==sha(path) and read(path)==main_lock["inputs"][db],"Input drift")
        require(all(sha(source(db).DATA/(r+".atr"))==v for r,v in report["labels"][db].items()),"Label drift")
    rows = []
    with (RUN/"records.csv").open(encoding="utf8") as f:
        expected = list(csv.DictReader(f))
    for db in CONFIG:
        for key in main_lock["inputs"][db]["blocks"]:
            _,rid,block = key.split("-")
            with np.load(RUN/f"pred-{key}.npz") as p,np.load(RUN/f"swap-{key}.npz") as q:
                d,v = dict(p),dict(q)
            require(fingerprint(d)==main_lock["records"][key] and
                    fingerprint(v)==swap["records"][key],"Prediction drift")
            rows.extend(evaluate(db,rid,int(block),{**d,**v}))
    for a,b in zip(rows,expected,strict=True):
        require(all(str(a[k])==b[k] for k in ("db","record","minute","budget","events","count","oracle")),
                "Control mismatch")
    table(RUN/"swaps.csv",rows)
    result = analyze(rows)
    save_json(RUN/"swaps.json",dict(utc=now(),lock=sha(SWAP),primary=sha(RUN/"summary.json"),
              table=sha(RUN/"swaps.csv"),results=result))
    for db,o in result.items():
        print(db,{m:v["hits"] for m,v in o["18"]["all"]["methods"].items()})


if __name__=="__main__":
    main()
