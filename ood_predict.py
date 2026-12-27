"""Freeze signal-only predictions for later ST, LTDB and paired noise challenges."""
from concurrent.futures import ProcessPoolExecutor
from confirm import (ROOT, DATA, PART, FS, STEP, N, require, now, sha, wfdb, processing, np,
                     save_json, fingerprint)
from prepare import DIGEST
from deep_predict import BLOCK, st, long, key, read, sources as previous
from scipy.signal import resample_poly
from wave_features import encode
from ood_model import inspect, PUB, MODELS, profile
from nst_noise import NOISE, noise
import nst_noise
import ood_fetch

RUN = ROOT/"runtime/ood"
LOCK = RUN/"prediction-lock.json"
CHALLENGE = ("original",*NOISE)


def sources():
    old = previous()
    require(old==read(ROOT/"deep/prediction-lock.json")["sources"], "Changed prior sources")
    require([a["weights"] for a in profile()["networks"]]==[sha(p) for p in MODELS],
            "Mismatch between reference and deployed networks")
    paths = ["ood/plan.md","ood/noise.json","ood/profile.json","ood_predict.py","ood_model.py",
             "ood_fit.py","ood_fetch.py","nst_noise.py","deep_audit.py","deep_study.py",
             "deep/prediction-lock.json","checksums.txt"]
    return {**old, **{name:sha(ROOT/name) for name in paths}}


def inputs():
    out = nst_noise.files()
    past = [read(ROOT/f"{db}/prediction-lock.json")["signals"] for db in ("risk","deep")]
    for rid in ood_fetch.files():
        h = sha(ood_fetch.DATA/(rid+".dat"))
        require(h not in {d[rid] for d in past}|{sha(st.DATA/(rid+".dat"))}, "Repeated ST slice")
        out[rid] = h
    for rid in long.files():
        out[rid] = sha(long.DATA/(rid+".dat"))
    for rid in PART:
        for ext in (".hea",".dat"):
            name = rid+ext
            out[name] = sha(DATA/name)
            require(out[name]==DIGEST[name], "Changed MIT input")
    return out


def tasks():
    return ([("st",r,8) for r in ood_fetch.subjects()] +
            [("long",r,j) for r in long.files()
             for j in range(38, wfdb.rdheader(str(long.DATA/r)).sig_len//(128*1800))] +
            [(kind,r,0) for r in PART for kind in CHALLENGE])


def mix(x, artifact, db=6):
    if x.shape!=artifact.shape or not np.isfinite([x,artifact]).all() or min(x.std(),artifact.std())<=0:
        raise ValueError("Invalid noise or signal")
    return x+(artifact-artifact.mean())*(x.std()/artifact.std())*10**(-db/20)


def signal(item):
    db,rid,j = item
    root,rate = (ood_fetch.DATA,st.RATE) if db=="st" else (long.DATA,128) if db=="long" else (DATA,FS)
    start = 0 if db=="st" else j*1800*rate
    rec = wfdb.rdrecord(str(root/rid),sampfrom=start,sampto=start+1800*rate,channels=[0])
    x = rec.p_signal[:,0]
    if rate!=FS:
        x = resample_poly(x,FS,rate)
    require(rec.fs==rate and len(x)==BLOCK and np.isfinite(x).all(),"Unexpected samples "+rid)
    return mix(x,noise(db)[:BLOCK]) if db in NOISE else x


def predict(item):
    x = signal(item)
    p = processing.xqrs_detect(x,FS,verbose=False)
    q = processing.gqrs_detect(sig=x,fs=FS)
    scores = inspect(encode(x,p,q,N))
    scores["primary"] = p
    np.savez(RUN/(key(item)+".npz"),**scores)
    return fingerprint(scores)


def freeze():
    require(not LOCK.exists(),"Existing prediction lock")
    RUN.mkdir(exist_ok=True,parents=True)
    cfg,signatures = sources(),inputs()
    if (PUB/LOCK.name).exists():
        require(signatures==read(PUB/LOCK.name)["signals"],"Signal mismatch")
    items,records = tasks(),{}
    with ProcessPoolExecutor(5) as pool:
        for i,(item,h) in enumerate(zip(items,pool.map(predict,items),strict=True),1):
            records[key(item)] = h
            if i%10==0:
                print(i,flush=True)
    require(sources()==cfg and inputs()==signatures,"Changed during prediction")
    save_json(LOCK,dict(utc=now(),sources=cfg,signals=signatures,records=records))
    print("Sealed",len(records),sha(LOCK))


if __name__=="__main__":
    freeze()
