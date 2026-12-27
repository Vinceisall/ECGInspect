"""A read-only feature tap and an independent artifact classifier."""
import json
from functools import lru_cache
import numpy as np
from scipy.special import expit, softmax
from robust_model import encode_hidden, PUB, context

EDGES = (.1,.3,.5,.8,1.2,2,3,5,8,12,18,25,35,45,55)
HEADS = ("coarse","spectrum","isolated")
SEEDS = (7421,7422,7423)


def spectral_signal(x,n):
    a = np.asarray(x[:3600*n],float).reshape(n,3600)
    f = np.fft.rfftfreq(3600,1/360)
    p = abs(np.fft.rfft((a-a.mean(1,keepdims=True))*np.hanning(3600)))**2
    u = np.column_stack([np.log(1e-8+np.sqrt(p[:,(f>=lo)&(f<hi)].sum(1)))
                         for lo,hi in zip(EDGES,EDGES[1:])])
    z = u-np.median(u,axis=0)
    z /= np.maximum(.2,1.4826*np.median(abs(z),axis=0))
    return np.column_stack([context(x,n),np.clip(z,-10,10)/3]).astype("f")


def frozen(ch,spec):
    reverse = ch.copy()
    reverse[:,0] *= -1
    features,rates = [],[]
    paths = sorted(PUB.glob("single-*.json"))
    if len(paths)!=3:
        raise ValueError("Missing count models")
    for path in paths:
        pair = []
        for inp in (ch,reverse):
            r,_,h = encode_hidden(inp,spec,path)
            pair.append(r)
            features.append(np.column_stack([h.mean(2),h.std(2)]))
        rates.append((pair[0]+pair[1])*.5)
    return np.mean(rates,axis=0),np.mean(features,axis=0)


def design(mode,hidden,spectrum):
    if mode not in HEADS:
        raise ValueError(mode)
    return np.column_stack([np.zeros_like(hidden) if mode=="spectrum" else hidden,
                            spectrum[:,:5],np.zeros_like(spectrum[:,5:]) if mode=="coarse" else spectrum[:,5:]])


@lru_cache(maxsize=1)
def parameters():
    return json.loads((PUB/"isolated.json").read_bytes())


def classify(x,head):
    v = (x-np.asarray(head["mean"],dtype="f"))/np.asarray(head["scale"],dtype="f")
    scores = []
    for net in head["nets"]:
        z = np.clip(v,-8,8)
        for i,(w,b) in enumerate(net):
            z = z@np.asarray(w,dtype="f").T+np.asarray(b,dtype="f")
            if i!=len(net)-1:
                z *= expit(z)
        scores.append(softmax(z,axis=1))
    return np.mean(scores,axis=0)


def explain(ch,signal):
    s = spectral_signal(signal,len(ch))
    rates,h = frozen(ch,s[:,:5])
    prob = classify(design("isolated",h,s),parameters()["isolated"])
    return dict(rates=rates.tolist(),prob=prob.tolist())
