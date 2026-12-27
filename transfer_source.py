"""Source-side data only. LTAFDB minutes 30-60 and the three CNN validation subsets."""
from concurrent.futures import ProcessPoolExecutor
from calibration_study import (lt, RATE, FS, RUN as PREV, edb, wfdb, processing, resample_poly,
                               truth, np, require, fingerprint, encode, ROOT, N)
from wave_data import cache_path
from wave_infer import symmetric

RUN = ROOT/"runtime/transfer"


def prepare(rid):
    rec = wfdb.rdrecord(str(lt.DATA/rid), channels=[0], sampfrom=1800*RATE, sampto=3600*RATE)
    x = resample_poly(rec.p_signal[:,0],FS,RATE)
    with np.load(PREV/(rid+".npz")) as saved:
        a = dict(saved)
    stamp = edb.read(PREV/"prediction-lock.json")
    require(fingerprint(a)==stamp["records"][rid], "Changed LTAFDB block")
    q = processing.gqrs_detect(sig=x,fs=FS)
    channels = encode(x,a["p1"],q,N)
    y = truth(rid,a)[1].sum(0)
    np.savez(RUN/("af-"+rid+".npz"), channels=channels, raw=a["cnn1"], y=y)
    return rid


def examples(db):
    if db=="af":
        for rid in lt.files():
            with np.load(RUN/("af-"+rid+".npz")) as z:
                yield rid,z["channels"],z["raw"].astype(float),z["y"]
    elif db in ("mit","svdb","incart"):
        for source,rid in edb.read(ROOT/"wave/training.json")["validation"]:
            if source==db:
                with np.load(cache_path(db,rid)) as z:
                    x=z["channels"]
                    y=z["targets"].sum((1,2))
                yield rid,x,symmetric(x).sum((1,2)).astype(float),y
    else:
        raise ValueError(db)


if __name__=="__main__":
    RUN.mkdir(parents=True,exist_ok=True)
    ids=lt.files()
    require(ids==lt.files(labels=True),"Missing LTAFDB labels")
    with ProcessPoolExecutor(4) as pool:
        for k,_ in enumerate(pool.map(prepare,ids),1):
            if k%12==0:
                print(k,flush=True)

