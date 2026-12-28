"""Freeze external predictions before loading any reference beats."""
from concurrent.futures import ProcessPoolExecutor
from rank_later_input import (ROOT,RUN,PUB,START,signals,read,require,sha,save_json,fingerprint,np)
from rank_model import scores
from rank_later_input import ARMS, SEEDS

PUB = PUB/"later"


def compare(x,s):
    return {m:scores(x,s,[ROOT/f"robust/single-{i}.json" if m=="previous" else PUB/f"{m}-{i}.json"
                          for i in SEEDS]) for m in ARMS}


from confirm import now

LOCK = RUN/"prediction-lock.json"


def sources():
    names = ["rank_"+k+".py" for k in ("train","model","fetch","input","export","predict","study")]
    names += ["rank_later_"+k+".py" for k in ("train","fetch","input","export","predict","study")]
    names += ["ranking/later.md","ranking/prediction-lock.json","ranking/later/parity.json","rank_overlap.py"]
    names += ["multi_train.py","multi_data.py","multi_model.py","wave_train.py","wave_infer.py",
              "wave_features.py","wave_data.py","wave/training.json","robust/training.json",
              "robust_study.py","transfer_study.py","deep_audit.py","prepare.py","confirm.py",
              "guard_model.py","edb_fetch.py","ltst_fetch.py","ranking/plan.md","ranking/parity.json"]
    names += [f"robust/single-{i}.json" for i in (7411,7412,7413)]
    names += [f"ranking/later/history-{i}.json" for i in SEEDS]
    names += [f"ranking/later/{m}-{i}.json" for m in ARMS[1:] for i in SEEDS]
    return {n:sha(ROOT/n) for n in names}


def inputs():
    result = {db:read(RUN/f"{db}.json") for db in START}
    for db,stamp in result.items():
        require(stamp["files"]==signals(db) and stamp["source"]==sha(ROOT/"rank_later_input.py") and
                list(stamp["records"])==list(stamp["files"]),"Signal mismatch")
    return result


def infer(task):
    rid,h = task
    with np.load(RUN/f"input-{rid}.npz") as z:
        d = dict(z)
    require(fingerprint(d)==h,"Cache mismatch")
    x,s = d["channels"],d["spec"]
    out = dict(primary=d["primary"])
    for m,v in compare(x,s).items():
        out[m] = v.mean(0)
        out[m+"_seed"] = v
    out["ratio"] = x[:,3:].sum((1,2))/np.maximum(1,x[:,1:3].sum((1,2)))
    np.savez(RUN/f"pred-{rid}.npz",**out)
    return fingerprint(out)


def main():
    require(not LOCK.exists(),"Already sealed")
    cfg,stamp = sources(),inputs()
    if (PUB/LOCK.name).exists():
        for db,v in read(PUB/LOCK.name)["inputs"].items():
            require(stamp[db]["files"]==v["files"],"Unexpected test cohort")
    tasks = [(r,h) for v in stamp.values() for r,h in v["records"].items()]
    hashes = {}
    with ProcessPoolExecutor(5) as pool:
        for (r,_),h in zip(tasks,pool.map(infer,tasks),strict=True):
            hashes[r] = h
            if len(hashes)%10==0:
                print(len(hashes),flush=True)
    require(cfg==sources() and stamp==inputs(),"Changed sources")
    save_json(LOCK,dict(utc=now(),sources=cfg,inputs=stamp,records=hashes))
    print(sha(LOCK))


if __name__=="__main__":
    main()
