"""No target data. Fit two small regularized rankers for consensus-low windows."""
from scipy.optimize import minimize
from ood_model import extract, MODELS
from confirm import ROOT, save_json, require
from transfer_source import examples
from guard_model import inspect, features, FEATURES, expit, np


def fit(z,y):
    mu = z.mean(axis=0)
    std = np.maximum(1e-6,z.std(axis=0))
    x = np.clip((z-mu)/std,-4,4)
    def objective(p):
        t = x@p[:-1]+p[-1]
        g = expit(t)-y
        loss = np.sum(np.logaddexp(0,t)-y*t)+10*np.sum(p[:-1]**2)
        return loss,np.r_[x.T@g+20*p[:-1],g.sum()]
    opt = minimize(objective,np.zeros(x.shape[1]+1),jac=True,method="L-BFGS-B",
                   options={"ftol":1e-12,"maxiter":500})
    require(opt.success,"Training failed")
    return dict(mean=mu.tolist(),std=std.tolist(),weights=opt.x[:-1].tolist(),bias=float(opt.x[-1]))


def train():
    zz,yy,counts = [],[],{}
    for db in ("mit","svdb","incart","af"):
        n = hits = windows = 0
        for rid,ch,raw,y in examples(db):
            d = inspect(ch)
            np.testing.assert_allclose(extract(ch,MODELS[0])[0].sum((1,2)),raw,rtol=1e-5,atol=1e-6)
            low = d["low"]
            zz.append(features(ch,d)[low])
            yy.append((y[low]>0).astype(float))
            n += 1
            hits += int(yy[-1].sum())
            windows += int(low.sum())
        counts[db] = dict(records=n,active=hits,windows=windows)
        print(db,counts[db],flush=True)
    z,y = np.concatenate(zz),np.concatenate(yy)
    require(0<y.sum()<len(y),"Insufficient source outcomes")
    return dict(features=FEATURES,sources=counts,reduced=fit(z[:,:-2],y),full=fit(z,y))


if __name__=="__main__":
    save_json(ROOT/"runtime/ood/guard.json",train())
