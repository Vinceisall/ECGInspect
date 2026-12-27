"""Inference on sealed, signal-only inputs, without access to labels."""
from concurrent.futures import ProcessPoolExecutor
from robust_model import infer, OLD, PREVIOUS
from robust_data import (RUN, PUB, SEEDS, ARMS, SCENES, START, signals, ROOT, sha, read,
                         np, require, fingerprint, save_json, nst_noise)
from confirm import now

LOCK = RUN/"prediction-lock.json"
MODELS = (*ARMS,"oldjoint","oldbands")


def weights(arm):
    if arm in ("oldjoint","oldbands"):
        return [OLD/f"{arm[3:]}-{s}.json" for s in PREVIOUS]
    return [PUB/f"{arm}-{s}.json" for s in SEEDS]


def sources():
    names = ["robust_"+s+".py" for s in ("train","grad","probe","data","fetch","predict",
                                          "export","study","model")]
    names += ["robust/"+s for s in ("training.json","prior.json","plan.md")]
    names += [f"robust/log-{m}-{s}.json" for s in SEEDS for m in ARMS]
    names += [p.relative_to(ROOT).as_posix() for m in MODELS for p in weights(m)]
    names += ["multi_data.py","multi_train.py","multi_model.py","edb_fetch.py","wave_data.py",
              "wave_train.py","wave_features.py","wave_infer.py","confirm.py","study.py",
              "prepare.py","ood_study.py","transfer_study.py","deep_audit.py","guard_model.py",
              "nst_noise.py","ltst_fetch.py","wave/training.json","ood/noise.json","multi/inputs.json"]
    return {n:sha(ROOT/n) for n in names}


def inputs():
    result = {}
    for db in START:
        stamp = read(RUN/f"inputs-{db}.json")
        require(stamp["files"]==signals(db) and stamp["source"]==sha(ROOT/"robust_data.py")
                and stamp["noise"]==nst_noise.files() and
                list(stamp["files"])==list(stamp["records"]),"Unexpected signals")
        result[db] = stamp
    return result


def estimate(task):
    rid,digest = task
    with np.load(RUN/f"input-{rid}.npz") as z:
        data = dict(z)
    require(fingerprint(data)==digest,"Unsealed inputs")
    out = dict(mask=data["mask"])
    anchor = {}
    for name in SCENES:
        ch,s = data[name+"_x"],data[name+"_s"]
        prefix = name+"_"
        out[prefix+"p"] = data[prefix+"p"]
        for m in MODELS:
            rate,prob,member,h = infer(ch,s,weights(m),latent=True)
            if m in ARMS:
                if name=="original":
                    anchor[m] = h
                else:
                    for tag,target in (("aligned",anchor[m]),("control",np.roll(anchor[m],90,axis=1))):
                        out[prefix+m+"_"+tag] = (1.-(h*target).sum(2)).mean((0,2))
            out[prefix+m] = rate.sum((1,2))
            if m!="single":
                out[prefix+m+"_prob"] = prob
            if m in ARMS:
                out[prefix+m+"_seeds"] = member
    np.savez(RUN/f"pred-{rid}.npz",**out)
    return fingerprint(out)


def main():
    require(not LOCK.exists(),"Predictions already sealed")
    cfg,files = sources(),inputs()
    if (PUB/LOCK.name).exists():
        for db,stamp in read(PUB/LOCK.name)["inputs"].items():
            require(stamp["files"]==files[db]["files"],"Different data")
    work = [(r,h) for d in files.values() for r,h in d["records"].items()]
    records = {}
    with ProcessPoolExecutor(7) as pool:
        for (r,_),h in zip(work,pool.map(estimate,work),strict=True):
            records[r] = h
            if len(records)%10==0:
                print(len(records),flush=True)
    require(cfg==sources() and files==inputs(),"Sources changed")
    save_json(LOCK,dict(utc=now(),sources=cfg,inputs=files,records=records))
    print(sha(LOCK))


if __name__=="__main__":
    main()
