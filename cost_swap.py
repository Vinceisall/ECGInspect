"""Extra rankers and a separate prediction manifest for the internal-validation follow-up."""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from shutil import copyfile
import numpy as np
from cost_model import ROOT, RUN, PUB, SEEDS, predict, context, scores
from cost_predict import sources
from cost_input import verify
from multi_model import forward
from transfer_study import read
from confirm import sha, fingerprint, require, save_json, now

EXTRA = ("uniform","swap")
SWAP = RUN/"swap-lock.json"


def extra(ch,s):
    return {m:scores(ch,s,[PUB/f"{m}-{seed}.json" for seed in SEEDS]) for m in EXTRA}


def explain(ch,signal):
    s = context(signal,len(ch))
    return {"cost_"+m:v.mean(0).tolist() for m,v in {**predict(ch,s),**extra(ch,s)}.items()}


def export():
    require(not SWAP.exists(),"Already sealed")
    db,rid = read(ROOT/"wave/training.json")["validation"][0]
    with np.load(ROOT/f"runtime/multi/{db}-{rid}.npz") as z:
        ch,s = z["ch"][0],z["spec"][0]
    parity = {}
    for seed in SEEDS:
        p = RUN/f"swap-history-{seed}.json"
        d = read(p)
        require(d["seed"]==seed and d["plan"]==sha(PUB/"swap.md") and
                d["start"]==sha(ROOT/f"robust/single-{seed}.json") and
                d["source"]==sha(ROOT/"cost_swap_train.py"),"Training drift")
        for m in EXTRA:
            name = f"{m}-{seed}"
            path = RUN/(name+".json")
            w = read(path)
            require(w["seed"]==seed and w["mode"]==m and w["epoch"]==d[m][-1]["epoch"]==6,"Checkpoint")
            ref = np.load(RUN/(name+".npy"))
            actual = forward(ch,s,path)[0]
            np.testing.assert_allclose(actual,ref,rtol=4e-5,atol=5e-6)
            parity[name] = float(abs(actual-ref).max())
            copyfile(path,PUB/path.name)
        copyfile(p,PUB/p.name)
    save_json(PUB/"swap-parity.json",parity)
    print(parity,flush=True)


def stamps():
    files = ["cost_swap.py","cost_swap_train.py","cost_swap_study.py","cost/swap.md","cost/swap-parity.json"]
    files += [f"cost/swap-history-{s}.json" for s in SEEDS]
    files += [f"cost/{m}-{s}.json" for m in EXTRA for s in SEEDS]
    return {**sources(),**{f:sha(ROOT/f) for f in files}}


def infer(item):
    key,h = item
    with np.load(RUN/f"input-{key}.npz") as z:
        d = dict(z)
    require(fingerprint(d)==h,"Bad input")
    v = extra(d["channels"],d["spec"])
    require(all(x.shape==(3,180) and np.isfinite(x).all() for x in v.values()),"Invalid prediction")
    np.savez(RUN/f"swap-{key}.npz",**v)
    return fingerprint(v)


def seal(wait):
    require(not SWAP.exists(),"Already sealed")
    cfg = stamps()
    deadline = time.monotonic()+wait
    files,hashes = {},{}
    with ProcessPoolExecutor(3) as pool:
        for db in ("af","st"):
            p = RUN/f"{db}.json"
            while not p.exists():
                require(time.monotonic()<deadline,"No inputs")
                time.sleep(5)
            blocks = verify(db)["blocks"]
            files[db] = sha(p)
            for i,(key,h) in enumerate(zip(blocks,pool.map(infer,blocks.items()),strict=True),1):
                hashes[key] = h
                if i%30==0:
                    print(db,i,flush=True)
    require(cfg==stamps() and files=={db:sha(RUN/f"{db}.json") for db in files},"Changed inputs")
    save_json(SWAP,dict(utc=now(),sources=cfg,inputs=files,records=hashes))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=["export","predict"])
    parser.add_argument("--wait",type=int,default=0)
    args = parser.parse_args()
    export() if args.stage=="export" else seal(args.wait)
