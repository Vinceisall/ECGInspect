"""Leave one source database out. No LTST inputs."""
from scipy.optimize import minimize
from guarded_counts import fit_exponent
from transfer_source import RUN,examples,ROOT,edb,np,require
from transfer_model import describe,apply,guarded,matrix,FIXED,CONTEXT
from confirm import save_json,table
from count_calibration import deviance
from study import inclusion

DBS=("mit","svdb","incart","af")


def source(db):
    items=list(examples(db))
    x=np.array([a[2] for a in items])
    y=np.array([a[3] for a in items])
    descriptions=[describe(a[1],a[2]) for a in items]
    z=np.stack([a[0] for a in descriptions])
    use=np.array([a[1]["anchors"]>=12 and a[1]["consistency"]>=.15 for a in descriptions])
    print(db,len(x),x.sum(),y.sum(),use.sum(),flush=True)
    return x,y,z,use


def fit(data,context,penalty,exponent):
    x,y,z,use=[np.concatenate(v) for v in zip(*data,strict=True)]
    x,y,z=x[use],y[use],z[use]
    width=len(FIXED)+(len(CONTEXT) if context else 0)
    z=z[:,:,:width].reshape(-1,width)
    mu=z.mean(0)
    std=np.maximum(z.std(0),1e-5)
    profile=dict(mean=mu.tolist(),std=std.tolist(),exponent=exponent,penalty=penalty,
                 names=list(FIXED+CONTEXT)[:width])
    a=matrix(z,x.ravel(),profile)
    base=guarded(x.ravel(),exponent)
    w=np.repeat(np.minimum(1,30/(1+x.sum(1))),x.shape[1])
    def objective(beta):
        t=a@beta
        rate=base*np.exp(t)
        value=w@(rate-y.ravel()*t)+.5*penalty*(beta@beta)
        grad=a.T@(w*(rate-y.ravel()))+penalty*beta
        return value,grad
    result=minimize(objective,np.zeros(width),jac=True,method="L-BFGS-B",
                    options={"ftol":1e-12,"maxiter":500})
    require(result.success,"No convergence")
    profile["weights"]=result.x.tolist()
    return profile


def evaluate(dataset,model,exponent):
    x,y,z,use=dataset
    g=guarded(x,exponent)
    if model=="raw":
        v=x
    elif model=="guarded":
        v=g
    else:
        v=np.stack([apply(r,t,model) for r,t in zip(x,z,strict=True)])
        if len(model["mean"])>len(FIXED):
            v[~use]=g[~use]
    hits=sum(inclusion(pred,18)@truth for pred,truth in zip(v,y,strict=True))
    return dict(deviance=deviance(v,y).mean(),mae=abs(v.sum(1)-y.sum(1)).mean(),
                predicted=v.sum(),actual=y.sum(),covered=hits,coverage=hits/y.sum())


if __name__=="__main__":
    RUN.mkdir(exist_ok=True,parents=True)
    data={db:source(db) for db in DBS}
    def anchor(train):
        return fit_exponent(*[np.concatenate(a) for a in list(zip(*train,strict=True))[:2]])
    rows=[]
    for test in DBS:
        train=[data[s] for s in DBS if s!=test]
        exponent=anchor(train)
        for m in ("raw","guarded"):
            rows.append(dict(test=test,exponent=exponent,method=m,penalty=0,**evaluate(data[test],m,exponent)))
        for m in ("fixed","adaptive"):
            for p in (10,50,250,1000):
                model=fit(train,m=="adaptive",p,exponent)
                rows.append(dict(test=test,exponent=exponent,method=m,penalty=p,**evaluate(data[test],model,exponent)))
    table(RUN/"development.csv",rows)
    for m in ("fixed","adaptive"):
        def risk(p):
            return np.mean([r["deviance"]/next(a["deviance"] for a in rows
                       if a["method"]=="guarded" and a["test"]==r["test"])
                       for r in rows if r["method"]==m and r["penalty"]==p])
        selected=min((10,50,250,1000),key=risk)
        print(m,selected,risk(selected))
        save_json(RUN/("model.json" if m=="adaptive" else "fixed.json"),
                  fit(list(data.values()),m=="adaptive",selected,anchor(list(data.values()))))

