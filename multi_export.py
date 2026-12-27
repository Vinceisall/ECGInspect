"""Check the NumPy deployment against each validation snapshot before copying."""
from shutil import copyfile

from confirm import require, save_json, np, sha, ROOT
from transfer_study import read
from multi_model import ARMS, SEEDS, PUB, forward
from multi_data import RUN, split, training_ids


def main():
    ids,val = split(training_ids())
    prev = read(ROOT/"wave/training.json")
    require(prev["train"]==list(map(list,ids)) and prev["validation"]==list(map(list,val)),
            "Unexpected split")
    report = {}
    with np.load(RUN/("-".join(val[0])+".npz")) as v:
        x,s = v["ch"][1,:32],v["spec"][1,:32]
    for seed in SEEDS:
        hist = read(RUN/f"history-{seed}.json")
        require(hist["inputs"]==sha(RUN/"inputs.json"), "Training sources changed")
        for arm in ARMS:
            name = f"{arm}-{seed}"
            path = RUN/(name+".json")
            d = read(path)
            require(d["mode"]==arm and d["seed"]==seed and len(hist[arm])==10 and
                    d["epoch"]==max(hist[arm],key=lambda row:row["mean"])["epoch"],
                    "Checkpoint selection mismatch")
            rate,prob = forward(x,s,path)
            with np.load(RUN/("torch-"+name+".npz")) as expected:
                report[name] = {}
                for key,value in (("rate",rate),("prob",prob)):
                    np.testing.assert_allclose(value,expected[key],rtol=2e-5,atol=2e-6)
                    report[name][key] = float(abs(value-expected[key]).max())
            copyfile(path,PUB/path.name)
        copyfile(RUN/f"history-{seed}.json",PUB/f"history-{seed}.json")
    copyfile(RUN/"inputs.json",PUB/"inputs.json")
    save_json(PUB/"parity.json",report)
    print(report)


if __name__=="__main__":
    main()
