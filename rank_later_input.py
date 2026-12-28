"""Construct one unlabelled list per record. No evaluation annotation access."""
from concurrent.futures import ProcessPoolExecutor
import argparse
from scipy.signal import resample_poly

from confirm import ROOT, FS, N, STEP, np, wfdb, sha, require, fingerprint, save_json
from multi_data import detect
from transfer_study import read
import rank_later_fetch as st
import edb_fetch as edb

PUB = ROOT/"ranking"
RUN = ROOT/"runtime/rank-later"
START = {"edb":3,"st":18}
ARMS = ("previous","ftcount","ftpure")
SEEDS = (7411,7412,7413)


def signals(db):
    folder = edb.DATA if db=="edb" else st.DATA
    ids = edb.files() if db=="edb" else st.files()
    files = {r:sha(folder/(r+".dat")) for r in ids}
    if db=="st":
        seen = [read(ROOT/f"{p}/prediction-lock.json")["signals"] for p in ("risk","deep","ood","multi")]
        seen.append(read(ROOT/"ood/followup-lock.json")["signals"])
        seen.append(read(ROOT/"robust/prediction-lock.json")["inputs"]["st"]["files"])
        seen.append(read(PUB/"prediction-lock.json")["inputs"]["st"]["files"])
        for rid,h in files.items():
            require(h not in {v[rid] for v in seen}|{sha(st.src.DATA/(rid+".dat"))},"ST range repeated")
    return files


def waveform(db,rid):
    folder = edb.DATA if db=="edb" else st.DATA
    start = START[db]*1800*250 if db=="edb" else 0
    r = wfdb.rdrecord(str(folder/rid),channels=[0],sampfrom=start,sampto=start+1800*250)
    require(r.fs==250 and r.sig_len==1800*250,"Bad duration")
    x = resample_poly(r.p_signal[:,0],FS,250)
    require(len(x)==N*STEP and np.isfinite(x).all(),"Bad signal")
    return x


def prepare(item):
    db,rid = item
    p,ch,spec = detect(waveform(db,rid))
    d = dict(primary=p,channels=ch,spec=spec)
    np.savez(RUN/f"input-{rid}.npz",**d)
    return fingerprint(d)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("db",choices=START)
    db = parser.parse_args().db
    RUN.mkdir(exist_ok=True,parents=True)
    require(not (RUN/"prediction-lock.json").exists(),"Already sealed")
    files = signals(db)
    hashes = {}
    with ProcessPoolExecutor(4) as pool:
        for r,h in zip(files,pool.map(prepare,[(db,r) for r in files]),strict=True):
            hashes[r] = h
            if len(hashes)%10==0:
                print(db,len(hashes),flush=True)
    require(files==signals(db),"Input changed")
    save_json(RUN/f"{db}.json",dict(records=hashes,files=files,source=sha(ROOT/"rank_later_input.py")))
