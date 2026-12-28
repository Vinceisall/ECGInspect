"""Post-hoc allocation sensitivity. Never feed density labels or references to the allocator."""
from collections import defaultdict
import csv
from cost_study import (np, RUN, PUB, ROOT, CONFIG, LOCK, reference, evaluate_events, BLOCK, order, read,
                        require, fingerprint, table, save_json, sha)
from cost_swap import SWAP

POLICIES = ("count","linear","swap")
FLOOR,CEILING,K = 9,36,18


def allocate(scores):
    """Give every list nine slots, then take the best remaining marginal count scores."""
    require(scores.ndim==2 and scores.shape[1]>=CEILING and np.isfinite(scores).all(),"Invalid batch")
    candidates = np.sort(scores,axis=1)[:,::-1][:,FLOOR:CEILING]
    winners = np.argsort(-candidates.ravel(),kind="stable")[:len(scores)*(K-FLOOR)]
    quotas = FLOOR+np.bincount(winners//(CEILING-FLOOR),minlength=len(scores))
    require(quotas.sum()==len(scores)*K and quotas.max()<=CEILING and quotas.min()>=FLOOR,"Quota error")
    return quotas


def sensitivity(scores,gains):
    require(len(scores)%4==0,"Expected batches of four")
    totals = []
    ix = np.arange(len(scores))
    for seed in range(30):
        groups = np.random.default_rng(76100+seed).permutation(ix).reshape(-1,4)
        quotas = np.empty(len(scores),dtype=int)
        for group in groups:
            quotas[group] = allocate(scores[group])
        totals.append(int(gains[ix,quotas-1].sum()))
    return totals


def report(rows):
    result = {}
    for db in CONFIG:
        subset = [r for r in rows if r["db"]==db]
        def total(k):
            return sum(int(r[k]) for r in subset)
        record_delta = defaultdict(int)
        for r in subset:
            record_delta[r["person"]] += int(r["count_flex"])-int(r["count_fixed"])
        v = dict(slots=total("slots"),events=total("events"),upper=total("upper"),bounded=total("bounded"),
                 fixed=total("count_fixed"),flex=total("count_flex"),
                 blocks_down=sum(int(r["count_flex"])<int(r["count_fixed"]) for r in subset),
                 blocks_up=sum(int(r["count_flex"])>int(r["count_fixed"]) for r in subset),
                 positive=sum(n>0 for n in record_delta.values()),negative=sum(n<0 for n in record_delta.values()),
                 largest_loss=min(record_delta.values()),largest_gain=max(record_delta.values()),
                 arms={m:{k:total(m+"_"+k) for k in ("fixed","flex")} for m in POLICIES})
        result[db] = v
    return result


def main():
    a,b = read(LOCK),read(SWAP)
    first,second = read(RUN/"summary.json"),read(RUN/"swaps.json")
    require(first["lock"]==sha(LOCK) and second["lock"]==sha(SWAP) and
            first["table"]==sha(RUN/"records.csv") and second["primary"]==sha(RUN/"summary.json"),
            "Wrong prediction lock")
    with (RUN/"records.csv").open(encoding="utf8") as f:
        control = {(r["db"],r["record"],int(r["minute"])):r for r in csv.DictReader(f) if r["budget"]=="18"}
    rows,rounds = [],{}
    for db,(start,n,hz) in CONFIG.items():
        ids = sorted(a["inputs"][db]["signals"])
        repeats = np.zeros(30,dtype=int)
        for block in range(start,start+n):
            arrays = []
            for rid in ids:
                key = f"{db}-{rid}-{block}"
                with np.load(RUN/f"pred-{key}.npz") as z,np.load(RUN/f"swap-{key}.npz") as w:
                    d,e = dict(z),dict(w)
                require(fingerprint(d)==a["records"][key] and fingerprint(e)==b["records"][key],"Cache changed")
                arrays.append(dict(primary=d["primary"],count=d["count"].mean(0),
                                   linear=d["linear"].mean(0),swap=e["swap"].mean(0)))
            scores = np.stack([d["count"] for d in arrays])
            quotas = allocate(scores)
            ranks = [{m:order(d[m]) for m in POLICIES} for d in arrays]
            truth = []
            for rid,d in zip(ids,arrays,strict=True):
                beats,regions,valid = reference(db,rid,block)
                fn,fp = evaluate_events(beats,d["primary"],BLOCK,regions)
                truth.append((fn+fp)*valid)
            # This allocation uses the reference only for a separate unattainable upper bound.
            ceiling = allocate(np.stack(truth))
            gains = []
            for r,y,k,q,idx in zip(ids,truth,quotas,ceiling,ranks,strict=True):
                orig = control[db,r,block*30]
                row = dict(db=db,record=r,person=orig["person"],minute=block*30,slots=int(k),
                           events=int(y.sum()),upper=int(np.sort(y)[-K:].sum()),bounded=int(np.sort(y)[-q:].sum()))
                for m in POLICIES:
                    curve = y[idx[m]].cumsum()
                    row[m+"_fixed"],row[m+"_flex"] = int(curve[K-1]),int(curve[k-1])
                    if m=="count":
                        gains.append(curve)
                require(int(orig["count"])==row["count_fixed"] and int(orig["events"])==row["events"],
                        "Mismatched original result")
                rows.append(row)
            repeats += sensitivity(scores,np.stack(gains))
        rounds[db] = repeats.tolist()
    table(RUN/"allocation.csv",rows)
    out = report(rows)
    save_json(RUN/"allocation.json",dict(source=sha(ROOT/"cost_allocation.py"),table=sha(RUN/"allocation.csv"),
              primary=sha(RUN/"summary.json"),extra=sha(RUN/"swaps.json"),results=out,rounds=rounds))
    print(out)
    for db,v in rounds.items():
        print(db,min(v),max(v))


if __name__=="__main__":
    main()
