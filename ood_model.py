"""Read frozen CNN activations without using labels or modifying earlier models."""
from functools import lru_cache
from pathlib import Path
import json
import numpy as np
from scipy.special import expit
from wave_infer import weights
from deep_model import MODELS, decompose
from risk_model import infer

PUB = Path(__file__).resolve().parent/"ood"
PROFILE = PUB/"profile.json"


@lru_cache(maxsize=1)
def profile():
    return json.loads(PROFILE.read_bytes())


@lru_cache(maxsize=5)
def layers(path):
    return weights(path)[1]


def forward(channels, path):
    """Mirror wave_infer.rates, exposing the last hidden layer before the two heads."""
    outputs, vectors = [], []
    if channels.ndim != 3 or channels.shape[1:] != (5,900) or not len(channels):
        raise ValueError("Expected ten-second five-channel segments")
    for start in range(0,len(channels),32):
        x = channels[start:start+32].astype(np.float32,copy=True)
        blocks = layers(path)
        for i,(w,b,k,stride,dilation) in enumerate(blocks):
            pad = dilation*(k//2)
            a = np.pad(x,((0,0),(0,0),(pad,pad)))
            windows = np.lib.stride_tricks.sliding_window_view(a,2*pad+1,axis=2)
            z = windows[:,:,::stride,::dilation].transpose(0,2,1,3).reshape(-1,w.shape[0]) @ w + b
            x = z.reshape(len(a),-1,len(b)).transpose(0,2,1)
            if i+1 < len(blocks):
                x = x*expit(x)
            if i+2 == len(blocks):
                features = np.concatenate([x.mean(2),x.std(2),x.max(2)],axis=1)
                vectors.append(np.arcsinh(features.astype(float)))
        outputs.append(np.logaddexp(x,0).reshape(len(x),2,10,15).sum(-1))
    return np.concatenate(outputs),np.concatenate(vectors)


def extract(x, path):
    if not np.isfinite(x).all():
        raise ValueError("Non-finite network input")
    alt = x.copy()
    alt[:,0] *= -1
    a,u = forward(x,path)
    b,v = forward(alt,path)
    return (a+b)*.5, (u+v)*.5


def distances(v, cfg):
    z = (v-np.asarray(cfg["mean"]))/np.asarray(cfg["scale"])
    transform = np.asarray(cfg["transform"])
    return np.linalg.norm(z @ transform,axis=1),np.linalg.norm(z,axis=1)


def roughness(x):
    sig = x[:,0].astype(float)
    return np.diff(sig,axis=1).std(1)/np.maximum(sig.std(1),.01)


def inspect(channels):
    cfg = profile()
    outputs, scores, diag = [], [], []
    for path, ref in zip(MODELS,cfg["networks"],strict=True):
        bins, v = extract(channels,path)
        a, b = distances(v,ref)
        outputs.append(bins)
        scores.append(a/ref["median"])
        diag.append(b/ref["diagonal"])
    raw = np.stack(outputs).sum(axis=(2,3)).astype(float)
    profiles = [infer(channels,r) for r in raw]
    result = decompose(np.stack([p[1] for p in profiles]))
    result.update(bins=np.mean(outputs,axis=0),average=raw.mean(0),fallback=np.array(profiles[0][2]),
                  distance=np.mean(scores,axis=0),diagonal=np.mean(diag,axis=0),
                  rough=roughness(channels),first=scores[0])
    result["low"] = result["members"].max(axis=0)<.5
    return result


def report(channels):
    r = inspect(channels)
    return dict(**{k:v.tolist() for k,v in r.items()},cut=profile()["cut"])
