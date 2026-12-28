"""Verify final checkpoint provenance and the portable forward pass before export."""
from shutil import copyfile
import numpy as np
from cost_model import ROOT, PUB, RUN, SEEDS, TRAIN
from multi_model import forward
from transfer_study import read
from confirm import require, sha, save_json


def main():
    require(not (RUN/"prediction-lock.json").exists(),"Already sealed")
    db,rid = read(ROOT/"wave/training.json")["validation"][0]
    with np.load(ROOT/f"runtime/multi/{db}-{rid}.npz") as z:
        ch,s = z["ch"][0],z["spec"][0]
    names,parity = [],{}
    for seed in SEEDS:
        path = RUN/f"history-{seed}.json"
        log = read(path)
        require(log["seed"]==seed and log["source"]==sha(ROOT/"cost_train.py") and
                log["plan"]==sha(PUB/"plan.md") and
                log["start"]==sha(ROOT/f"robust/single-{seed}.json"),"Unexpected model source")
        names.append(path.name)
        for arm in TRAIN:
            name = f"{arm}-{seed}"
            src = RUN/(name+".json")
            weights = read(src)
            require(weights["mode"]==arm and weights["seed"]==seed and
                    weights["epoch"]==log[arm][-1]["epoch"]==6,"Invalid checkpoint")
            actual = forward(ch,s,src)[0]
            ref = np.load(RUN/(name+".npy"))
            np.testing.assert_allclose(actual,ref,atol=5e-6,rtol=4e-5)
            names.append(src.name)
            parity[name] = float(abs(actual-ref).max())
    for n in names:
        copyfile(RUN/n,PUB/n)
    save_json(PUB/"parity.json",parity)
    print(parity)


if __name__=="__main__":
    main()
