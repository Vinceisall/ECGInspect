"""Unlabelled cross-database stress pairs. Same exact positions and noises at three gains."""
from concurrent.futures import ProcessPoolExecutor
import argparse
from scipy.signal import resample_poly
import edb_fetch as edb
import robust_fetch as st
from multi_data import challenge, detect, nst_noise
from confirm import ROOT, FS, STEP, N, np, require, sha, save_json, wfdb, fingerprint
from transfer_study import read

RUN = ROOT/"runtime/robust"
PUB = ROOT/"robust"
SCENES = ("original","db0","db6","db12")
START = {"edb":2,"st":14}
SEEDS = (7411,7412,7413)
ARMS = ("single","joint","project","pair","both")


def participants(db):
    return edb.files() if db=="edb" else st.files()


def signals(db):
    path = edb.DATA if db=="edb" else st.DATA
    ids = participants(db)
    h = {r:sha(path/(r+".dat")) for r in ids}
    if db=="st":
        prev = [read(ROOT/p)["signals"] for p in ("risk/prediction-lock.json","deep/prediction-lock.json",
                "ood/prediction-lock.json","ood/followup-lock.json","multi/prediction-lock.json")]
        for rid,v in h.items():
            require(v not in {d[rid] for d in prev}|{sha(st.src.DATA/(rid+".dat"))},"Duplicate ST range")
    return h


def waveform(db,rid):
    path = edb.DATA if db=="edb" else st.DATA
    offset = 1800*250*START[db] if db=="edb" else 0
    rec = wfdb.rdrecord(str(path/rid),sampfrom=offset,sampto=offset+1800*250,channels=[0])
    require(rec.fs==250 and rec.sig_len==1800*250,"Unexpected length")
    x = resample_poly(rec.p_signal[:,0],FS,250)
    require(np.isfinite(x).all() and len(x)==STEP*N,"Invalid ECG")
    return x


def versions(x,db,seq):
    mixed,labels = challenge(x,"test",seq+(200 if db=="edb" else 400))
    delta = mixed-x
    return dict(original=x,db0=x+10**.3*delta,db6=mixed,db12=x+10**(-.3)*delta),labels


def prepare(task):
    db,seq,rid = task
    variants,mask = versions(waveform(db,rid),db,seq)
    out = dict(mask=mask)
    for name,x in variants.items():
        p,ch,spec = detect(x)
        out[name+"_p"],out[name+"_x"],out[name+"_s"] = p,ch,spec
    np.savez(RUN/f"input-{rid}.npz",**out)
    return fingerprint(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("db",choices=START)
    args = parser.parse_args()
    db = args.db
    RUN.mkdir(exist_ok=True,parents=True)
    require(not (RUN/"prediction-lock.json").exists(),"Prediction lock exists")
    noise,files = nst_noise.files(),signals(db)
    work = [(db,i,r) for i,r in enumerate(files)]
    hashes = {}
    with ProcessPoolExecutor(5) as pool:
        for rid,value in zip(files,pool.map(prepare,work),strict=True):
            hashes[rid] = value
            if len(hashes)%10==0:
                print(db,len(hashes),flush=True)
    require(files==signals(db) and noise==nst_noise.files(),"Input changed")
    save_json(RUN/f"inputs-{db}.json",dict(files=files,noise=noise,records=hashes,
              source=sha(ROOT/"robust_data.py")))


if __name__=="__main__":
    main()
