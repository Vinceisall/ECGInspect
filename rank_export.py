"""Export final checkpoints after portable inference parity tests."""
from shutil import copyfile
from rank_input import ROOT, RUN, PUB, ARMS, SEEDS, np, sha, read, save_json, require
from multi_model import forward


def main():
    hashes = read(ROOT/"robust/training.json")["inputs"]
    require(all(sha(ROOT/f"runtime/multi/{name}.npz")==h for name,h in hashes.items()),"Cache changed")
    db,r = read(ROOT/"wave/training.json")["validation"][0]
    with np.load(ROOT/f"runtime/multi/{db}-{r}.npz") as d:
        x,s = d["ch"][0],d["spec"][0]
    parity,names = {},[]
    for seed in SEEDS:
        log = f"history-{seed}.json"
        names.append(log)
        hist = read(RUN/log)
        require(hist["source"]==sha(ROOT/"rank_train.py") and hist["seed"]==seed,"Training mismatch")
        for arm in ARMS:
            key = f"{arm}-{seed}"
            path = RUN/(key+".json")
            model = read(path)
            require(model["seed"]==seed and model["mode"]==arm and model["epoch"]==hist[arm][-1]["epoch"]==8,
                    "Wrong checkpoint")
            ref = np.load(RUN/(key+".npy"))
            rates,_ = forward(x,s,path)
            np.testing.assert_allclose(rates,ref,atol=5e-6,rtol=4e-5)
            parity[key] = float(abs(rates-ref).max())
            names.append(path.name)
    for n in names:
        copyfile(RUN/n,PUB/n)
    save_json(PUB/"parity.json",parity)
    print(parity)


if __name__=="__main__":
    main()
