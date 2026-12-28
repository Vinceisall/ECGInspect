"""Post-hoc audit of gains and losses. Publish ranks and aggregates only."""
import csv
from rank_input import PUB, np, require, fingerprint, sha, read, save_json
import rank_study as first
import rank_later_study as later


def audit(study,folder,base,method):
    lock = read(folder/"prediction-lock.json")
    table = folder/"records.csv"
    require(sha(table)==read(folder/"summary.json")["table"],"Table changed")
    with table.open(encoding="utf8") as f:
        rows = [r for r in csv.DictReader(f) if r["budget"]=="18"]
    delta = lambda r:int(r[method])-int(r[base])
    result = []
    for fn in (max,min):
        row = fn(rows,key=delta)
        rid,db = row["record"],row["db"]
        with np.load(study.RUN/f"pred-{rid}.npz") as z:
            d = dict(z)
        require(fingerprint(d)==lock["records"][rid],"Prediction changed")
        beats,regions,valid = study.reference(db,rid)
        missed,extra = study.evaluate_events(beats,d["primary"],study.BLOCK,regions)
        y = (missed+extra)*valid
        require(int(y.sum())==int(row["events"]),"Reference changed")
        a,b = (study.order(d[m]) for m in (base,method))
        cases = {}
        for k in study.BUDGETS:
            items = []
            for j in sorted(set(a[:k])^set(b[:k])):
                items.append(dict(index=int(j),old=int(np.where(a==j)[0][0])+1,
                                  new=int(np.where(b==j)[0][0])+1,valid=bool(valid[j]),
                                  fn=int(missed[j]*valid[j]),fp=int(extra[j]*valid[j])))
            left,right = int(y[a[:k]].sum()),int(y[b[:k]].sum())
            require(right-left==sum((t["fn"]+t["fp"])*(1 if t["new"]<=k else -1)
                                   for t in items),"Swap changed")
            cases[str(k)] = dict(old=left,new=right,items=items)
        require(cases["18"]["new"]-cases["18"]["old"]==delta(row),"Wrong example")
        result.append(dict(record=rid,events=int(y.sum()),cases=cases))
    return dict(table=sha(table),base=base,method=method,examples=result)


if __name__=="__main__":
    stages = [audit(first,PUB,"count","pure"),audit(later,PUB/"later","previous","ftpure")]
    save_json(PUB/"examples.json",dict(source=sha(PUB.parent/"rank_cases.py"),stages=stages))
