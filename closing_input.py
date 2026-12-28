"""Local score cache. No reference beats or attributed errors are accessed here."""
from concurrent.futures import ProcessPoolExecutor
from scipy.signal import resample_poly
from closing_fetch import CONFIG, DATA, ROOT, files
from joint_planner import priorities
from multi_data import detect
from confirm import FS, STEP, N, np, sha, wfdb, save_json, fingerprint, require

RUN = ROOT/"runtime/closing"
PUB = ROOT/"closing"
LOCK = RUN/"lock.json"


def one(task):
    db,rid = task
    start,n,rate = CONFIG[db]
    r = wfdb.rdrecord(str(DATA/db/rid),channels=[0],sampto=1800*rate)
    x = resample_poly(r.p_signal[:,0],FS,rate)
    require(n==1 and rate==r.fs and len(x)==N*STEP and np.isfinite(x).all(),"Invalid slice")
    p,ch,features = detect(x)
    d = dict(primary=p,score=np.asarray(priorities(ch,x)))
    np.savez(RUN/f"{db}-{rid}.npz",**d)
    return fingerprint(d)


def signals(db):
    return {rid:[sha(DATA/db/(rid+ext)) for ext in (".dat",".hea")] for rid in files(db)}


def sources():
    names = ["closing_fetch.py","closing_input.py","joint_planner.py","scheduling.py","cost_model.py",
             "multi_model.py","rank_model.py","wave_infer.py","wave_features.py","multi_data.py",
             "confirm.py","prepare.py","cost/plan.md","closing/plan.md","ltst_fetch.py","ltaf_fetch.py",
             "rank_later_fetch.py","guard_model.py"]+[f"cost/count-{s}.json" for s in (7411,7412,7413)]
    return {n:sha(ROOT/n) for n in names}


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("db",choices=CONFIG)
    db = parser.parse_args().db
    RUN.mkdir(exist_ok=True,parents=True)
    require(not LOCK.exists(),"Sealed run")
    stamp,src = signals(db),sources()
    hashes = {}
    with ProcessPoolExecutor(4) as pool:
        tasks = [(db,r) for r in stamp]
        for r,h in zip(stamp,pool.map(one,tasks),strict=True):
            hashes[r] = h
            if len(hashes)%10==0:
                print(db,len(hashes),flush=True)
    require(stamp==signals(db) and src==sources(),"Updated source")
    save_json(RUN/f"{db}.json",dict(signals=stamp,sources=src,records=hashes))
