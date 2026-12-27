"""Separate temporal replication and intermittent noise, sealed before scoring."""
from concurrent.futures import ProcessPoolExecutor
from scipy.signal import resample_poly
from ood_predict import (ROOT, PUB, RUN, st, np, now, read, sha, wfdb, profile, sources,
                         save_json, N, STEP, FS, require, processing, encode, fingerprint, NOISE)
from guard_model import assess
import guard_fetch
import nst_noise

LOCK = RUN/"followup-lock.json"


def configuration():
    prior = sources()
    require(prior==read(PUB/"prediction-lock.json")["sources"], "Original protocol changed")
    names = ["guard_fetch.py","guard_model.py","guard_fit.py","guard_predict.py","ood/guard.json",
             "ood/followup.md","ood_study.py","ood/receipt.json","ood/prediction-lock.json"]
    return {**prior,**{n:sha(ROOT/n) for n in names}}


def signals():
    nst_noise.files()
    records = guard_fetch.files()
    seen = [read(ROOT/f"{d}/prediction-lock.json")["signals"] for d in ("ood","risk","deep")]
    current = {r:sha(guard_fetch.DATA/(r+".dat")) for r in records}
    for r,h in current.items():
        require(h not in {v[r] for v in seen}|{sha(st.DATA/(r+".dat"))}, "Duplicate ST range")
    return current


def challenge(x, sequence):
    y = x.copy().reshape(N,STEP)
    types = np.zeros(N,dtype=int)
    rng = np.random.default_rng(20270103+sequence)
    ids = rng.choice(N,size=(3,10),replace=False)
    window = np.ones(STEP)
    window[:90] = np.sin(np.linspace(0,np.pi/2,90))**2
    window[-90:] = window[:90][::-1]
    for j,name in enumerate(NOISE,1):
        rec = wfdb.rdrecord(str(nst_noise.DATA/name),physical=False)
        bank = rec.d_signal[90*STEP:180*STEP,1].astype(float).reshape(90,STEP)
        for i,v in zip(ids[j-1],bank[rng.choice(90,10,replace=False)],strict=True):
            noise = (v-v.mean())*window
            denom = np.sqrt(np.mean(noise**2))
            require(denom>0 and y[i].std()>0,"Constant input")
            y[i] += noise*y[i].std()/denom*10**(-6/20)
            types[i] = j
    return y.ravel(),types


def estimate(x):
    p = processing.xqrs_detect(x,FS,verbose=False)
    q = processing.gqrs_detect(sig=x,fs=FS)
    scores = assess(encode(x,p,q,N),x)
    scores["primary"] = p
    return scores


def predict(pair):
    seq,rid = pair
    rec = wfdb.rdrecord(str(guard_fetch.DATA/rid),sampto=1800*st.RATE,channels=[0])
    require(rec.fs==st.RATE and rec.sig_len==1800*st.RATE,"Short recording")
    x = resample_poly(rec.p_signal[:,0],FS,st.RATE)
    data = estimate(x)
    altered,mask = challenge(x,seq)
    perturbed = estimate(altered)
    for name in ("distance","deep","rough","spectral"):
        data["shift_"+name] = perturbed[name]
    data["mask"] = mask
    np.savez(RUN/("follow-"+rid+".npz"),**data)
    return fingerprint(data)


def freeze():
    require(not LOCK.exists(),"Follow-up already locked")
    cfg,files = configuration(),signals()
    if (PUB/LOCK.name).exists():
        require(files==read(PUB/LOCK.name)["signals"],"Input mismatch")
    records = {}
    with ProcessPoolExecutor(5) as pool:
        for rid,h in zip(files,pool.map(predict,enumerate(files)),strict=True):
            records[rid] = h
            if len(records)%10==0:
                print(len(records),flush=True)
    require(cfg==configuration() and files==signals(),"Changed sources")
    save_json(LOCK,dict(utc=now(),sources=cfg,signals=files,records=records))
    print("Sealed",len(records),sha(LOCK))


if __name__=="__main__":
    freeze()
