"""Simulate shared review quotas using one fitted model per held-out batch."""
from collections import defaultdict
import numpy as np
from prepare import N, check_split, subject
from round2 import MODELS, expanded_dev
from study import csv_out, train, predict

SEED = 20261225
POLICIES = {"fixed":(18,18), "bounded":(9,36), "free":(0,N)}
COLUMNS = {m:MODELS[m] for m in ("fusion","direction")}


def batches(ids, seed):
    """Yield groups of records, always keeping a subject in a single group."""
    people = sorted({subject(r) for r in ids})
    for group in np.array_split(np.random.default_rng(seed).permutation(people), 5):
        yield [r for r in ids if subject(r) in group]


def select(scores, tie, policy):
    """Maximum additive score under an integer budget and per-record bounds."""
    scores, tie = np.asarray(scores), np.asarray(tie)
    if (scores.ndim != 2 or scores.shape[1] != N or scores.shape != tie.shape
            or not np.isfinite(scores).all()):
        raise ValueError("Expected finite [records, 180] score and tie arrays")
    low, high = POLICIES[policy]
    ranked = np.lexsort((tie, -scores), axis=1)
    row = np.arange(len(scores))[:,None]
    chosen = np.zeros(scores.shape, dtype=bool)
    chosen[row,ranked[:,:low]] = True
    left = (18-low)*len(scores)
    if left:
        pool = (row*N + ranked[:,low:high]).ravel()
        priority = np.lexsort((tie.ravel()[pool], -scores.ravel()[pool]))
        chosen.ravel()[pool[priority[:left]]] = True
    return chosen


def simulate(data, seed, predictions=None):
    result = []
    for batch, ids in enumerate(batches(list(data),seed),1):
        held = {subject(r) for r in ids}
        train_set = {r:d for r,d in data.items() if subject(r) not in held}
        fitted = train(train_set,COLUMNS)
        scores = {"ratio": np.vstack([data[r][0][:,1] for r in ids])}
        for m,cols in COLUMNS.items():
            scores[m] = np.vstack([predict(fitted[m],data[r][0][:,cols]) for r in ids])
        tie = np.random.default_rng([seed,batch]).random((len(ids),N))
        fn,fp = [np.vstack([data[r][col] for r in ids]) for col in (1,2)]
        errors = fn+fp
        for policy in POLICIES:
            # Reference-based ceiling for this batch only. Never used in ranking.
            bound = int(errors[select(errors,tie,policy)].sum())
            for m,s in scores.items():
                mask = select(s,tie,policy)
                order = np.lexsort((tie, -s), axis=1)
                if errors[mask].sum()>bound or mask.sum()!=len(ids)*18:
                    raise ValueError("Infeasible quota or ceiling")
                for i,r in enumerate(ids):
                    result.append(dict(seed=seed,batch=batch,record=r,subject=subject(r),
                        method=m,policy=policy,selected=int(mask[i].sum()),
                        fn=int(fn[i].sum()),fp=int(fp[i].sum()),
                        covered_fn=int(fn[i,mask[i]].sum()), covered_fp=int(fp[i,mask[i]].sum()),
                        hit=int((errors[i,mask[i]]>0).sum()),batch_ceiling=bound,
                        starts_s=" ".join(str(k*10) for k in order[i] if mask[i,k])))
        if predictions is not None:
            for i,r in enumerate(ids):
                for j in range(N):
                    predictions.append(dict(record=r,batch=batch,start_s=j*10,tie=tie[i,j],
                                            **{m:s[i,j] for m,s in scores.items()}))
    return result


def report(rows):
    summary = []
    for m in ("fusion","direction","ratio"):
        fixed = {}
        for policy in POLICIES:
            group = [r for r in rows if r["method"]==m and r["policy"]==policy]
            def total(key):
                return sum(r[key] for r in group)
            by_id = defaultdict(lambda: [0,0])
            for r in group:
                by_id[r["subject"]][0] += r["covered_fn"]+r["covered_fp"]
                by_id[r["subject"]][1] += r["fn"]+r["fp"]
            if policy=="fixed":
                fixed = by_id
            delta = [v[0]-fixed[k][0] for k,v in by_id.items() if v[1]]
            n = total("fn")+total("fp")
            count = total("covered_fn")+total("covered_fp")
            allocation = [r["selected"] for r in group]
            summary.append(dict(seed=group[0]["seed"], method=m,policy=policy,
                    selected=total("selected"),min_per_record=min(allocation),max_per_record=max(allocation),
                    unreviewed=allocation.count(0),covered=count,errors=n,coverage=count/n if n else None,
                    fn_coverage=total("covered_fn")/total("fn") if total("fn") else None,
                    fp_coverage=total("covered_fp")/total("fp") if total("fp") else None,
                    hit_rate=total("hit")/total("selected"),
                    macro=np.mean([a/b for a,b in by_id.values() if b]) if n else None,
                    better=sum(d>0 for d in delta),worse=sum(d<0 for d in delta),
                    same=sum(d==0 for d in delta),
                    ceiling=sum({r["batch"]:r["batch_ceiling"] for r in group}.values())))
    return summary


def sensitivity(rows):
    result = []
    for m in ("fusion","direction","ratio"):
        fixed = {r["seed"]:r["covered"] for r in rows if r["method"]==m and r["policy"]=="fixed"}
        for policy in POLICIES:
            group = [r for r in rows if r["method"]==m and r["policy"]==policy]
            delta = np.array([r["covered"]-fixed[r["seed"]] for r in group])
            rates = [r["coverage"] for r in group]
            result.append(dict(method=m,policy=policy,repeats=len(group),median=np.median(rates),
                min_coverage=min(rates),max_coverage=max(rates),min_gain=min(delta),
                median_gain=np.median(delta),max_gain=max(delta),positive_rounds=int(sum(delta>0)),
                median_worse=np.median([r["worse"] for r in group])))
    return result


if __name__ == "__main__":
    check_split()
    data = expanded_dev()
    all_rows = []
    for seed in range(SEED,SEED+30):
        predictions = [] if seed==SEED else None
        details = simulate(data,seed,predictions)
        scores = report(details)
        if seed==SEED:
            csv_out("batch_predictions.csv",predictions)
            csv_out("batch_records.csv",details)
            for r in scores:
                print(r["method"],r["policy"],r["covered"],r["ceiling"],r["better"],r["worse"])
        all_rows.extend(scores)
    csv_out("batch_rounds.csv",all_rows)
    csv_out("batch_sensitivity.csv",sensitivity(all_rows))
