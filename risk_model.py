"""Record bootstrap uncertainty, selective swaps and count intervals."""
from functools import lru_cache
from pathlib import Path
import json
import math
import numpy as np

from transfer_model import apply, describe, guarded, PROFILE

BUNDLE = Path(__file__).resolve().parent/"risk/bundle.json"
SEED = 20261231
B = 128
BUDGETS = (5, 10, 20, 30, 100)


@lru_cache(maxsize=2)
def read_config(path):
    return json.loads(path.read_text(encoding="utf8"))


def conformal_cut(residuals, alpha=.1):
    a=np.asarray(residuals,float)
    if a.ndim!=1 or not a.size or not np.isfinite(a).all() or np.any(a<0) or not 0<alpha<1:
        raise ValueError("Invalid calibration residuals")
    k=math.ceil((1-alpha)*(len(a)+1))
    if k>len(a):
        raise ValueError("Not enough calibration records")
    return float(np.sort(a)[k-1])


def interval(mu, cutoff, scaled=True):
    if not np.isfinite([mu,cutoff]).all() or min(mu,cutoff)<0:
        raise ValueError("Invalid interval inputs")
    radius=cutoff*(math.sqrt(1+mu) if scaled else 1.)
    return [max(0,math.floor(mu-radius)), math.ceil(mu+radius)]


def top(x):
    return np.argsort(-x,kind="stable")


def decision(raw, adjusted, draws, k, quantile=.1):
    """Freeze the shared selections. Pair strongest addition with weakest removal."""
    raw,adjusted,draws=(np.asarray(v,float) for v in (raw,adjusted,draws))
    if (raw.ndim!=1 or raw.shape!=adjusted.shape or draws.ndim!=2
        or draws.shape[1]!=len(raw) or draws.shape[0]<2 or not 1<=k<=len(raw)
        or not 0<=quantile<=.5 or any(not np.isfinite(v).all() for v in (raw,adjusted,draws))):
        raise ValueError("Invalid scores or budget")
    baseline=top(raw)
    full=top(adjusted)
    before=set(baseline[:k])
    after=set(full[:k])
    inc=[int(i) for i in full[:k] if i not in before]
    out=[int(i) for i in full[:k-1:-1] if i in before]
    chosen=before.copy()
    pairs=[]
    for a,b in zip(inc,out,strict=True):
        margin=draws[:,a]-draws[:,b]
        lower=float(np.quantile(margin,quantile))
        accept=lower>0
        if accept:
            chosen.remove(b)
            chosen.add(a)
        pairs.append(dict(incoming=a,outgoing=b,lower=lower,
                          votes=int((margin>0).sum()),accepted=accept))
    # Only the membership decision uses the lower bound. Preserve CNN order if no swap.
    order=baseline if chosen==before else np.r_[full[np.isin(full,list(chosen))],
                                                  full[~np.isin(full,list(chosen))]]
    return dict(order=order.tolist(),pairs=pairs,accepted=len(chosen-before),k=k)


def infer(channels, raw, bundle=None):
    config=read_config(BUNDLE) if bundle is None else bundle
    point=read_config(PROFILE)
    x=np.asarray(raw,float)
    z,info=describe(channels,x)
    fallback=len(x)<12 or info["anchors"]<12 or info["consistency"]<.15
    if fallback:
        adjusted=guarded(x,point["exponent"])
        return adjusted,np.tile(adjusted,(B,1)),True
    draws=np.stack([apply(x,z,profile) for profile in config["members"]])
    if len(draws)!=B:
        raise ValueError("Invalid bootstrap ensemble")
    return apply(x,z,point),draws,False


def report(channels, raw):
    adjusted,draws,fallback=infer(channels,raw)
    bounds=np.quantile(draws,[.1,.9],axis=0).T.tolist() if not fallback else None
    config=read_config(BUNDLE)
    plans={str(b):decision(raw,adjusted,draws,math.ceil(len(raw)*b/100)) for b in BUDGETS}
    mu=float(adjusted.sum())
    band=interval(mu,config["scaled"]) if len(raw)==180 and not fallback else None
    return dict(plans=plans,boot=B,fallback=fallback,bounds=bounds,total=mu,interval=band)

