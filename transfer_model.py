"""Signal-only adaptation of frozen CNN scores. All statistics are per recording."""
import json
from pathlib import Path
import numpy as np
from guarded_counts import guarded

PROFILE=Path(__file__).resolve().parent/"transfer/model.json"
FIXED=("bias","log_score","p_only","q_only","p_count","roughness","large_amplitude")
CONTEXT=("rr_deviation","irregularity","noise_change","level_change","p_atypical",
         "p_only_atypical","q_only_typical","p_only_short","q_only_gap","background_disagreement")


def describe(channels, raw):
    """Compare unmatched markers to the consensus morphology and RR of this record."""
    ch=np.asarray(channels,float)
    n=len(raw)
    if ch.shape!=(n,5,900) or not n or not np.isfinite(ch).all():
        raise ValueError("Invalid five-channel input")
    x,p,q,po,qo=ch.transpose(1,0,2).reshape(5,-1)
    a,b=np.flatnonzero(p),np.flatnonzero(qo)
    trusted=a[po[a]==0]
    rr=np.diff(a)
    rr=rr[(rr>=20)&(rr<=200)]
    typical=np.median(rr) if len(rr) else 75.
    mad=np.median(abs(rr-typical))/typical if len(rr) else .2

    def snippets(idx):
        v=np.pad(x,14,mode="edge")[idx[:,None]+np.arange(29)]
        v-=v.mean(axis=1,keepdims=True)
        return v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-8)
    proto=np.median(snippets(trusted),axis=0) if len(trusted)>=12 else np.zeros(29)
    norm=np.linalg.norm(proto)
    proto/=max(norm,1e-8)

    def similarity(idx):
        if norm<.15:
            return np.full(len(idx),.5)
        return np.clip(np.maximum.reduce([snippets(np.clip(idx+k,0,len(x)-1))@proto
                                          for k in (-3,0,3)]),0.,1.)

    def block(idx, z):
        result=np.zeros(n)
        np.maximum.at(result,idx//900,z)
        return result

    prev=np.diff(a,prepend=(a[0] if len(a) else 0)-typical)
    follow=np.diff(a,append=(a[-1] if len(a) else 0)+typical)
    pos=np.searchsorted(a,b)
    dist=np.minimum(b-np.r_[-1000,a][pos],np.r_[a,len(x)+1000][pos]-b)
    bad=1-similarity(a)
    good=similarity(b)
    signal=ch[:,0]
    amp=signal.std(axis=1)
    rough=np.diff(signal,axis=1).std(axis=1)/np.maximum(amp,.01)
    counts=ch[:,1:].sum(2)
    ponly,qonly=counts[:,2:].T
    ratio=(ponly+qonly)/np.maximum(counts[:,:2].sum(1),1)
    z=np.column_stack([np.ones(n),np.log(np.maximum(raw,.001)),np.log1p(ponly),
        np.log1p(qonly),counts[:,0],rough,amp,
        block(a,np.minimum(2,abs(prev/typical-1))),np.full(n,mad),
        np.log((rough+.02)/(np.median(rough)+.02)),np.log((amp+.02)/(np.median(amp)+.02)),
        block(a,bad),block(a,bad*po[a]),block(b,good),
        block(a,po[a]*np.clip(1-np.minimum(prev,follow)/typical,0,1)),
        block(b,good*np.clip(dist/typical,0,1)),np.full(n,ratio.mean())])
    return z,dict(anchors=int(len(trusted)),rr_ms=round(float(typical*1000/90)),
                  irregularity=float(mad),consistency=float(norm),disagreement=float(ratio.mean()))


def matrix(z,raw,profile):
    width=len(profile["mean"])
    v=np.clip((z[:,:width]-profile["mean"])/profile["std"],-3,3)
    v[:,0]=1.
    return v/(1+raw[:,None])


def apply(raw,z,profile):
    raw=np.asarray(raw,float)
    v=matrix(z,raw,profile)
    pred=guarded(raw,profile["exponent"])
    return pred*np.exp(np.clip(v@profile["weights"],-1.5,1.5))


def adapt(channels,raw):
    raw=np.asarray(raw,float)
    z,info=describe(channels,raw)
    config=json.loads(PROFILE.read_text(encoding="utf8"))
    if len(raw)<12 or info["anchors"]<12 or info["consistency"]<.15:
        info["fallback"]=True
        return guarded(raw,config["exponent"]),info
    info["fallback"]=False
    return apply(raw,z,config),info

