"""Score sealed predictions. Report residual capture and detection coverage separately."""
from scipy.special import gammaln, logsumexp, xlogy
from deep_predict import (RUN, LOCK, N, tasks, key, sha, sources, inputs, read, require,
                          fingerprint, now, save_json, np, ROOT)
from risk_study import labels, st, long
from confirm import table
from risk_model import top

BUDGETS = (10, 5, 20, 30)
METHODS = ("previous", "deep", "head", "joint", "raw_sd", "center", "single", "average", "random")
SEED = 20270101


def count_losses(raw, y):
    """Poisson scoring models. The mixture and the plug-in share their mean."""
    def logp(mu):
        return xlogy(y, mu) - mu - gammaln(y+1)
    if not np.all(np.isfinite(raw) & (raw > 0)):
        raise ValueError("Expected positive finite Poisson rates")
    ll = logp(raw)
    return dict(single=-ll[0], average=-logp(raw.mean(0)),
                mixture=np.log(len(raw))-logsumexp(ll, axis=0))


def block(item, a, y, valid):
    db, rid, j = item
    mu, raw = a["center"], a["raw"]
    require(raw.shape == (5, N) and valid.dtype == bool and valid.any(), "Invalid data")
    require(np.allclose(a["joint"]**2, sum(a[k]**2 for k in ("deep", "head", "interaction")),
                        rtol=1e-9, atol=1e-15), "Variance decomposition")
    ae = abs(y-mu)*valid
    err = y*valid
    meta = dict(cohort=db, record=rid, block=j)
    row = dict(**meta, valid=int(valid.sum()), actual=int(err.sum()), residual=ae.sum(),
               fallback=int(a["fallback"]))
    scores = {k:a[k] for k in ("previous", "deep", "head", "joint", "center")}
    scores.update(raw_sd=raw.std(0), single=raw[0], average=raw.mean(0))
    for name in ("single", "average", "center"):
        row["ae_"+name] = abs(y-scores[name])[valid].sum()
    for name, loss in count_losses(raw, y).items():
        row["nll_"+name] = loss[valid].sum()
    for name in ("deep", "head", "interaction", "joint"):
        row["var_"+name] = (a[name][valid]**2).sum()
    order = {k:top(v) for k,v in scores.items()}
    picks = []
    for pct in BUDGETS:
        result = dict(**meta, budget=pct)
        k = N*pct//100
        for name, idx in order.items():
            result["captured_"+name] = ae[idx[:k]].sum()
            result["hits_"+name] = int(err[idx[:k]].sum())
        result["captured_random"] = ae.sum()*pct/100
        result["hits_random"] = err.sum()*pct/100
        picks.append(result)
    cand = order["deep"][18:]
    cand = cand[valid[cand]]
    case = None
    if len(cand):
        i = int(cand[np.argmax(ae[cand])])
        case = dict(**meta, segment=i, actual=int(y[i]), center=mu[i], residual=ae[i],
                    deep=a["deep"][i], previous=a["previous"][i],
                    rank=int(np.flatnonzero(order["deep"]==i)[0]+1),
                    **{f"net{m+1}":v for m,v in enumerate(a["members"][:, i])})
    return row, picks, case


def paired(groups, delta, denom):
    ids, idx = np.unique(groups, return_inverse=True)
    x, y = (np.bincount(idx, weights=v) for v in (delta, denom))
    require(len(ids)>1 and y.sum()>0 and np.all(y<y.sum()), "Insufficient groups")
    draws = np.random.default_rng(SEED).integers(len(ids), size=(10000, len(ids)))
    a, b = x[draws].sum(1), y[draws].sum(1)
    leave = (x.sum()-x)/(y.sum()-y)
    return dict(delta=x.sum()/y.sum(), ci=np.quantile(a[b>0]/b[b>0], [.025,.975]).tolist(),
                leave=[leave.min(),leave.max()], positive=int((x>0).sum()), negative=int((x<0).sum()))


def summarize(rows, picks):
    def col(name, data=rows):
        return np.array([float(r[name]) for r in data])
    ids = [r["record"] for r in rows]
    n = int(col("valid").sum())
    ae = col("residual")
    summary = dict(groups=len(set(ids)), blocks=len(rows), valid=n, actual=int(col("actual").sum()),
                   residual=ae.sum(), fallback=int(col("fallback").sum()))
    summary["mae"] = {k:col("ae_"+k).sum()/n for k in ("single","average","center")}
    summary["nll"] = {k:col("nll_"+k).sum()/n for k in ("single","average","mixture")}
    summary["nll_improvement"] = paired(ids,col("nll_average")-col("nll_mixture"),col("valid"))
    summary["variance"] = {k:col("var_"+k).sum()/col("var_joint").sum()
                           for k in ("deep","head","interaction")}
    for pct in BUDGETS:
        part = [r for r in picks if int(r["budget"])==pct]
        require([(r["record"],r["block"]) for r in rows] ==
                [(r["record"],r["block"]) for r in part], "Mismatched blocks")
        captured = {k:col("captured_"+k,part) for k in METHODS}
        methods = {k:dict(capture=captured[k].sum()/ae.sum(), hits=col("hits_"+k,part).sum())
                   for k in METHODS}
        summary[str(pct)] = dict(methods=methods,
              vs_previous=paired(ids,captured["deep"]-captured["previous"],ae),
              vs_center=paired(ids,captured["deep"]-captured["center"],ae))
    return summary


def score():
    stamp = read(LOCK)
    items = tasks()
    require(stamp["sources"]==sources() and stamp["signals"]==inputs() and
            list(stamp["records"])==[key(i) for i in items], "Invalid sources")
    cache = {}
    for item in items:
        with np.load(RUN/(key(item)+".npz")) as data:
            cache[item] = dict(data)
        require(fingerprint(cache[item])==stamp["records"][key(item)], "Changed prediction")
    st.files(labels=True)
    long.files(labels=True)
    rows, picks, cases = [], [], []
    for item, a in cache.items():
        y, valid = labels(item,a["primary"])
        row, group, case = block(item,a,y,valid)
        rows.append(row)
        picks.extend(group)
        if case:
            cases.append(case)
    summary = {db:summarize([r for r in rows if r["cohort"]==db],
                            [r for r in picks if r["cohort"]==db]) for db in ("st","long")}
    for name, data in (("blocks",rows),("selections",picks),("misses",cases)):
        table(RUN/(name+".csv"),data)
    save_json(RUN/"summary.json",summary)
    save_json(RUN/"receipt.json",dict(utc=now(),lock=sha(LOCK),scorer=sha(ROOT/"deep_study.py"),
        results={n:sha(RUN/n) for n in ("blocks.csv","selections.csv","misses.csv","summary.json")}))
    print("Scored",len(rows), "blocks")


if __name__ == "__main__":
    score()
