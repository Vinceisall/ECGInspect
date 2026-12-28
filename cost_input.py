"""Extract independently detected half-hours. No evaluation references."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import time

from scipy.signal import resample_poly
from multi_data import np, detect, wfdb, FS, N, STEP
from cost_fetch import DATA, CONFIG, files, cohort, bounds, fetch
from cost_model import ROOT, RUN
from confirm import fingerprint, save_json, require, sha
from transfer_study import read


def catalog(db,ids):
    start,count,hz = CONFIG[db]
    return [(rid,block,f"{db}-{rid}-{block}") for rid in ids for block in range(start,start+count)]


def stamps(db,ids):
    return {r:{ext:sha(DATA/db/(r+"."+ext)) for ext in ("dat","hea")} for r in ids}


def prepare(task):
    db,rid,block,key = task
    start,count,hz = CONFIG[db]
    offset = (block-start)*hz*1800
    rec = wfdb.rdrecord(str(DATA/db/rid),sampfrom=offset,sampto=offset+1800*hz,channels=[0])
    require(rec.fs==hz and rec.sig_len==1800*hz,"Wrong sampling")
    x = resample_poly(rec.p_signal[:,0],FS,hz)
    require(len(x)==N*STEP and np.isfinite(x).all(),"Bad samples")
    p,ch,s = detect(x)
    arrays = dict(primary=p,channels=ch,spec=s)
    np.savez(RUN/f"input-{key}.npz",**arrays)
    return fingerprint(arrays)


def verify(db):
    ids = files(db)
    d = read(RUN/(db+".json"))
    require(d["signals"]==stamps(db,ids) and d["source"]==sha(ROOT/"cost_input.py") and
            list(d["blocks"])==[k for _,_,k in catalog(db,ids)],"Input changed")
    return d


def main(db,wait):
    RUN.mkdir(exist_ok=True,parents=True)
    require(not (RUN/"prediction-lock.json").exists(),"Already sealed")
    ids = cohort(db)
    pending = set(ids)
    deadline = time.monotonic()+wait
    records,signals = {},{}
    with ProcessPoolExecutor(3) as pool:
        while pending:
            ready = sorted(r for r in pending if (DATA/db/(r+".dat")).exists())[:6]
            if not ready:
                require(time.monotonic()<deadline,"Waiting for missing ranges "+str(sorted(pending)))
                time.sleep(5)
                continue
            for rid in ready:
                fetch(db,rid,False)
            signals.update(stamps(db,ready))
            tasks = [(db,*item) for item in catalog(db,ready)]
            for task,h in zip(tasks,pool.map(prepare,tasks),strict=True):
                records[task[-1]] = h
            pending.difference_update(ready)
            print(db,len(records),flush=True)
    require(stamps(db,files(db))==signals,"Signal changed")
    save_json(RUN/(db+".json"),dict(signals={r:signals[r] for r in ids},
              blocks={k:records[k] for _,_,k in catalog(db,ids)},source=sha(ROOT/"cost_input.py")))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("db",choices=CONFIG)
    parser.add_argument("--wait",type=int,default=0)
    a = parser.parse_args()
    main(a.db,a.wait)
