"""Post-hoc sensitivity analysis. Never rewrite the original scores or locks."""
from pathlib import Path
from scipy.optimize import minimize
from calibration_study import (PUBLIC, RUN, RATE, SEED, lt, edb, sha, fingerprint, np,
                               wfdb, BEATS, require, truth, fit_both, adjust, deviance,
                               table, save_json, sources, inclusion)

KNOTS = np.log([.001, .01, .05, .2, 1., 5., 20.])


def eligible(samples, gap=10.):
    """Withhold complete windows intersecting leading silence or long gaps."""
    ref = np.asarray(samples, float) / RATE
    if not len(ref) or np.any(np.diff(ref) < 0) or ref[-1] >= 3600:
        raise ValueError("Invalid reference times")
    left = np.arange(360)*10
    ok = left >= ref[0]
    for a, b in zip(ref, np.r_[ref[1:], 3600.], strict=True):
        if b-a > gap:
            ok &= (left+10 <= a) | (left >= b)
    return ok.reshape(2, 180)


def basis(x):
    z = np.log(x)
    return np.stack([np.interp(z, KNOTS, v) for v in np.eye(len(KNOTS))], axis=-1)


def smooth_fit(x, y):
    """Fit log-rate offsets with a penalty favoring identity and slope >= .1."""
    design = basis(x)
    def objective(t):
        z = design @ t
        return (x*np.exp(z) - y*z).sum() + 10*t@t, design.T@(x*np.exp(z)-y) + 20*t
    result = minimize(objective, np.zeros(len(KNOTS)), jac=True, method="SLSQP",
                      constraints={"type":"ineq", "fun":lambda t: np.diff(t)+.9*np.diff(KNOTS)},
                      options={"ftol":1e-9, "maxiter":500})
    require(result.success and min(np.diff(result.x+KNOTS)) > 0, "Non-monotone fit")
    return result.x


def local_maps(x, y, ok, folds):
    # Learn on first-block labels of OTHER records only. Evaluate both blocks.
    maps = {m: np.zeros_like(x) for m in ("local_scale", "local_power", "smooth")}
    fits = {}
    for key in np.unique(folds):
        held = folds == key
        mask = ok[:, 0] & ~held[:, None]
        train, labels = x[:, 0][mask], y[:, 0][mask]
        pars = fit_both(train, labels)
        for name, params in pars.items():
            maps["local_"+name][held] = adjust(x[held], params)
        offsets = smooth_fit(train, labels)
        maps["smooth"][held] = x[held]*np.exp(basis(x[held])@offsets)
        fits[str(key)] = dict(**pars, offsets=offsets.tolist())
    return maps, fits


def summarize(ids, x, y, ok, methods):
    result, rows, bins = {}, [], []
    for k in (0, 1):
        valid, ref = ok[:, k], y[:, k]
        n = valid.sum(1)
        require(n.min() > 0, "No eligible windows")
        base = x[:, k]
        band = np.digitize(base, [.01,.05,.2,1,5])
        d0 = (deviance(base, ref)*valid).sum(1)
        group = {}
        actual = (ref*valid).sum(1)
        for name, predictions in dict(raw=x, **methods).items():
            pred = predictions[:, k]
            order = np.argsort(base, axis=1, kind="stable")
            require(np.array_equal(order, np.argsort(pred, axis=1, kind="stable")), "Ranks changed")
            d = (deviance(pred, ref)*valid).sum(1)
            mu = (pred*valid).sum(1)
            gain = d0-d
            hits = np.array([inclusion(v,18)@t for v,t in zip(pred,ref*valid,strict=True)])
            entry = dict(n=n.sum(), actual=actual.sum(), total=mu.sum(), covered=hits.sum(),
                         mae=abs(actual-mu).mean(), deviance=d.sum()/n.sum(),
                         gain=gain.sum()/n.sum(), wins=(gain>0).sum(), losses=(gain<0).sum(),
                         omitted=(ref*(~valid)).sum())
            if name in ("power", "scale"):
                idx = np.random.default_rng(SEED).integers(len(ids),size=(10000,len(ids)))
                entry["ci"] = np.quantile(gain[idx].sum(1)/n[idx].sum(1),[.025,.975]).tolist()
            group[name] = entry
            for i, rid in enumerate(ids):
                rows.append(dict(block=k,record=rid,method=name,n=n[i],actual=actual[i],
                                 predicted=mu[i],covered=hits[i],deviance=d[i]/n[i],gain=gain[i]/n[i]))
            for j in range(6):
                mask = valid & (band==j)
                if mask.any():
                    bins.append(dict(block=k,method=name,band=j,n=mask.sum(),
                                     actual=ref[mask].mean(),predicted=pred[mask].mean()))
        result[str(k)] = group
    return result, rows, bins


def main():
    stamp = edb.read(RUN/"prediction-lock.json")
    require(stamp["sources"]==sources() and sha(RUN/"edb.json")==stamp["profile"], "Check inputs")
    ids = lt.files(labels=True)
    require(ids==sorted(stamp["records"]), "Records changed")
    profile = edb.read(RUN/"edb.json")
    folds = np.random.default_rng(SEED).permutation(len(ids)) % 6
    xx, yy, refs, gaps = [], [], [], []
    for rid in ids:
        with np.load(RUN/(rid+".npz")) as z:
            data = dict(z)
        require(fingerprint(data)==stamp["records"][rid], "Predictions changed")
        a = wfdb.rdann(str(lt.DATA/rid), "atr", sampto=3600*RATE-1)
        ref = np.array([s for s,t in zip(a.sample,a.symbol,strict=True) if t in BEATS])
        refs.append(ref)
        xx.append([data["cnn0"], data["cnn1"]])
        yy.append(truth(rid,data).sum(1))
        gaps.append(dict(record=rid,first_seconds=ref[0]/RATE,max_gap=np.diff(ref).max()/RATE))
    x, y = np.asarray(xx, float), np.asarray(yy)
    dest = RUN/"sensitivity"
    dest.mkdir(exist_ok=True)
    table(dest/"support.csv", gaps)
    results = {}
    for gap in (5,10,30):
        ok = np.array([eligible(ref, gap) for ref in refs])
        maps = {name:adjust(x,p) for name,p in profile.items()}
        local, fits = local_maps(x,y,ok,folds)
        summary, rows, bins = summarize(ids,x,y,ok,{**maps,**local})
        results[str(gap)] = summary
        if gap==10:
            save_json(dest/"fits.json", fits)
            table(dest/"records.csv", rows)
            table(dest/"bins.csv", bins)
    save_json(dest/"summary.json",results)
    save_json(dest/"audit.json",dict(script=sha(Path(__file__)), lock=sha(RUN/"prediction-lock.json"),
              files={name:sha(dest/name) for name in ("summary.json","records.csv","support.csv","bins.csv","fits.json")}))


if __name__ == "__main__":
    main()
