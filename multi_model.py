"""Window context before baseline removal, shared by training and inference."""
from functools import lru_cache
from pathlib import Path
import json

import numpy as np
from scipy.special import expit, softmax
from guard_model import BANDS
from wave_infer import weights

PUB = Path(__file__).resolve().parent/"multi"
SEEDS = (7301, 7302)
ARMS = ("plain", "aug", "bands", "joint")


def context(x, n):
    x = np.asarray(x, float)
    if n < 1 or x.ndim != 1 or len(x)<n*3600 or not np.isfinite(x).all():
        raise ValueError("Invalid waveform")
    a = x[:n*3600].reshape(n,3600)
    power = abs(np.fft.rfft((a-a.mean(1,keepdims=True))*np.hanning(3600)))**2
    f = np.fft.rfftfreq(3600,1/360)
    u = np.stack([np.log(np.sqrt(power[:,(f>=lo)&(f<hi)].sum(1))+1e-8)
                  for lo,hi in BANDS],axis=1)
    residual = u-np.median(u,axis=0)
    spread = np.maximum(.2,1.4826*np.median(abs(residual),axis=0))
    return (np.clip(residual/spread,-6,6)/3).astype(np.float32)



@lru_cache(maxsize=8)
def dense(path):
    d = json.loads(path.read_bytes())
    return {k:tuple(np.array(v,dtype=np.float32) for v in d[k])
            for k in ("fusion","offset","noise")}


def linear(x,params):
    w,b = params
    return x@w.T+b


def forward(ch,spec,path):
    if ch.shape!=(len(ch),5,900) or spec.shape!=(len(ch),5) or not len(ch):
        raise ValueError("Inconsistent inputs")
    arm,layers = weights(path)
    params = dense(path)
    if arm in ("plain","aug"):
        spec = np.zeros_like(spec)
    rates,logits = [],[]
    for start in range(0,len(ch),32):
        x = ch[start:start+32].astype(np.float32,copy=False)
        for i,(w,b,k,stride,dilation) in enumerate(layers):
            if i==len(layers)-1:
                pooled = np.column_stack([x.mean(2),spec[start:start+len(x)]])
                z = linear(pooled,params["fusion"])
                h = z*expit(z)
                logits.append(softmax(linear(h,params["noise"]),axis=1))
            pad = dilation * (k//2)
            a = np.pad(x, ((0,0),(0,0),(pad,pad)))
            patches = np.lib.stride_tricks.sliding_window_view(a, 2*pad+1, axis=2)
            patches = patches[:,:,::stride,::dilation].transpose(0,2,1,3)
            z = patches.reshape(-1, w.shape[0]) @ w + b
            x = z.reshape(len(a),-1,len(b)).transpose(0,2,1)
            if i+1 < len(layers):
                x = x * expit(x)
        x += linear(h,params["offset"])[:,:,None]
        rates.append(np.logaddexp(x,0).reshape(-1,2,10,15).sum(3))
    result = np.concatenate(rates),np.concatenate(logits)
    if not all(np.isfinite(v).all() for v in result):
        raise ValueError("Invalid model output")
    return result


def predict(ch,spec,arm="joint",folder=PUB):
    rev = ch.copy()
    rev[:,0] *= -1
    pairs = []
    for seed in SEEDS:
        path = folder/f"{arm}-{seed}.json"
        pairs.append([forward(a,spec,path) for a in (ch,rev)])
    by_seed,probs = [np.stack([np.mean([item[i] for item in pair],axis=0)
                              for pair in pairs]) for i in range(2)]
    return by_seed.mean(0),probs.mean(0),by_seed


def explain(ch,signal):
    rates,probs,_ = predict(ch,context(signal,len(ch)))
    return dict(rates=rates.tolist(),prob=probs.tolist())
