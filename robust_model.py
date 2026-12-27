"""Deploy the unchanged architecture with paired training and a new seed set."""
from pathlib import Path
import numpy as np
from scipy.special import expit, softmax
from multi_model import weights, dense, linear, context, PUB as OLD, SEEDS as PREVIOUS

PUB = Path(__file__).resolve().parent/"robust"


def encode_hidden(ch,spec,path):
    if ch.shape!=(len(ch),5,900) or spec.shape!=(len(ch),5) or not len(ch):
        raise ValueError("Inconsistent inputs")
    arm,layers = weights(path)
    params = dense(path)
    if arm in ("plain","aug"):
        spec = np.zeros_like(spec)
    rates,logits,hidden = [],[],[]
    for start in range(0,len(ch),32):
        x = ch[start:start+32].astype(np.float32,copy=False)
        for i,(w,b,k,stride,dilation) in enumerate(layers):
            if i==len(layers)-1:
                hidden.append(x.reshape(len(x),24,10,15).mean(3))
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
    return *result,np.concatenate(hidden)


def infer(ch,s,paths,latent=False):
    flipped = ch.copy()
    flipped[:,0] *= -1
    rates,prob,features = [],[],[]
    for path in paths:
        r1,p1,h1 = encode_hidden(ch,s,path)
        r2,p2,h2 = encode_hidden(flipped,s,path)
        if latent:
            features.extend([h1,h2])
        rates.append((r1+r2)*.5)
        prob.append((p1+p2)*.5)
    rates = np.stack(rates)
    result = rates.mean(0),np.mean(prob,axis=0),rates.sum((2,3))
    if latent:
        x = np.stack(features)
        return *result,x/np.maximum(np.linalg.norm(x,axis=2,keepdims=True),1e-8)
    return result


def explain(ch,signal):
    spec = context(signal,len(ch))
    result = {}
    for name in ("joint","both"):
        paths = sorted(PUB.glob(name+"-*.json"))
        if len(paths)!=3:
            raise ValueError("Expected three paired models")
        rates,probs,_ = infer(ch,spec,paths)
        result[name] = dict(rates=rates.tolist(),prob=probs.tolist())
    return result
