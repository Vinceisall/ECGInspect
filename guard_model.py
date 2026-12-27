"""Local spectral shift and source-trained error ranking are different tasks."""
from functools import lru_cache
import json
import numpy as np
from scipy.special import expit
from ood_model import PUB, inspect
from transfer_model import describe

BANDS = ((.2,1),(1,5),(5,15),(15,35),(35,55))
PROFILE = PUB/"guard.json"
FEATURES = ("log_center","log_sd","log_average","log_peak","log_extra","log_mismatch",
            "rr_change","p_shape","q_gap","rough","distance","diagonal")


def spectral(x, n):
    """One-sided robust z score for excess band energy within a completed recording."""
    if n < 1 or len(x)<n*3600 or not np.isfinite(x).all():
        raise ValueError("Invalid waveform")
    a = np.asarray(x[:n*3600],float).reshape(n,3600)
    a = a-a.mean(1,keepdims=True)
    power = abs(np.fft.rfft(a*np.hanning(3600)))**2
    f = np.fft.rfftfreq(3600,1/360)
    amps = np.stack([np.sqrt(power[:,(f>=lo)&(f<hi)].sum(1)) for lo,hi in BANDS],axis=1)
    u = np.log(amps+1e-8)
    loc = np.median(u,axis=0)
    spread = np.maximum(.2,1.4826*np.median(abs(u-loc),axis=0))
    z = (u-loc)/spread
    return np.maximum(0,z.max(1)),np.argmax(z,axis=1)


def features(ch, d):
    v,_ = describe(ch,d["average"])
    log = lambda v:np.log(np.maximum(v,1e-6))
    return np.column_stack([log(d["center"]),log(d["deep"]),log(d["average"]),
                            log(d["members"].max(0)),v[:,2:4],v[:,7],v[:,12],v[:,15],
                            d["rough"],d["distance"],d["diagonal"]])


@lru_cache(maxsize=1)
def config():
    return json.loads(PROFILE.read_bytes())


def predict_head(z, model):
    w = np.array(model["weights"])
    x = np.clip((z[:,:len(w)]-model["mean"])/model["std"],-4,4)
    return expit(x@w+model["bias"])


def assess(ch, x):
    d = inspect(ch)
    z = features(ch,d)
    d["guard"] = predict_head(z,config()["full"])
    d["reduced"] = predict_head(z,config()["reduced"])
    d["spectral"],d["band"] = spectral(x,len(ch))
    return d
