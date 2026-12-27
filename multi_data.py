"""Prepare original and matched detector reruns. Never use LTSTDB here."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from scipy.signal import resample_poly

from confirm import ROOT, FS, STEP, N, processing, wfdb, np, require, sha, save_json
from wave_data import SOURCES, training_ids, split, cache_path, targets, encode
from multi_model import context
import nst_noise

RUN = ROOT/"runtime/multi"
# Start, stop (exclusive), channel, windows of each type
BANKS = {"train":(0,90,0,20), "val":(90,120,0,10), "test":(120,180,1,10)}


@lru_cache(maxsize=3)
def bank(name):
    return wfdb.rdrecord(str(nst_noise.DATA/name),physical=False).d_signal


def challenge(x, part, seq):
    first,last,ch,k = BANKS[part]
    rng = np.random.default_rng(73100+1000*list(BANKS).index(part)+seq)
    y = x.copy()
    view = y[:N*STEP].reshape(N,STEP)
    labels = np.zeros(N,dtype=np.int64)
    selected = rng.choice(N,(3,k),replace=False)
    ramp = np.ones(STEP)
    ramp[:90] = np.sin(np.linspace(0,np.pi/2,90))**2
    ramp[-90:] = ramp[:90][::-1]
    for j,name in enumerate(nst_noise.NOISE,1):
        chunks = bank(name)[first*STEP:last*STEP,ch].reshape(-1,STEP)
        for i,idx in zip(selected[j-1],rng.choice(len(chunks),k,replace=False),strict=True):
            v = chunks[idx].astype(float)
            noise = (v-v.mean())*ramp
            denom = np.sqrt(np.mean(noise**2))
            scale = view[i].std()
            require(denom>0 and scale>0, "Flat challenge window")
            db = rng.choice([0,6,12]) if part=="train" else 6
            view[i] += noise*(scale/denom)*10**(-db/20)
            labels[i] = j
    return y,labels


def detect(x):
    p = processing.xqrs_detect(x,FS,verbose=False)
    q = processing.gqrs_detect(sig=x,fs=FS)
    return p,encode(x,p,q,N),context(x,N)


def prepare(task):
    part,seq,(db,rid) = task
    directory,rate = SOURCES[db]
    rec = wfdb.rdrecord(str(directory/rid),channels=[0])
    x = resample_poly(rec.p_signal[:,0],FS,rate)
    require(rec.fs==rate and N*STEP<=len(x)<(N+1)*STEP, "Bad record")
    altered,labels = challenge(x,part,seq)
    p,ch,spec = detect(altered)
    with np.load(cache_path(db,rid)) as a:
        require(len(x)==int(a["length"]), "Source length changed")
        np.savez(RUN/f"{db}-{rid}.npz",ch=np.stack([a["channels"],ch]),
                 spec=np.stack([context(x,N),spec]),
                 y=np.stack([a["targets"],targets(db,rid,p,len(x))]),
                 label=np.stack([np.zeros_like(labels),labels]))
    return {ext:sha(directory/(rid+ext)) for ext in (".dat",".hea",".atr")} | {
        "cache":sha(cache_path(db,rid))}


if __name__=="__main__":
    RUN.mkdir(parents=True,exist_ok=True)
    nst_noise.files()
    tasks = [(part,i,pair) for part,ids in zip(("train","val"),split(training_ids()),strict=True)
             for i,pair in enumerate(ids)]
    hashes = {}
    with ProcessPoolExecutor(5) as pool:
        for task,h in zip(tasks,pool.map(prepare,tasks),strict=True):
            hashes["-".join(task[-1])] = h
            if len(hashes)%10==0:
                print(len(hashes),flush=True)
    save_json(RUN/"inputs.json",hashes)
