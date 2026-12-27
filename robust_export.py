"""Publish only after the 15 final models pass deployment checks."""
import shutil
from multi_model import forward
from robust_data import PUB, RUN, SEEDS, ARMS, np, ROOT, require, sha, read, save_json


def main():
    report = {}
    prev = read(ROOT/"wave/training.json")
    with np.load(ROOT/"runtime/multi"/("-".join(prev["validation"][0])+".npz")) as z:
        x,s = z["ch"][1,:64],z["spec"][1,:64]
    names = ["prior.json"]
    for arm in ARMS:
        for seed in SEEDS:
            base = f"{arm}-{seed}"
            path = RUN/(base+".json")
            log = read(RUN/("log-"+base+".json"))
            cfg = read(path)
            require(cfg["mode"]==log["arm"]==arm and cfg["seed"]==log["seed"]==seed and
                    log["source"]==sha(ROOT/"robust_train.py") and
                    cfg["epoch"]==len(log["epochs"])==8,"Changed run")
            rate,prob = forward(x,s,path)
            with np.load(RUN/("torch-"+base+".npz")) as z:
                report[base] = {}
                for key,v in (("rate",rate),("prob",prob)):
                    np.testing.assert_allclose(v,z[key],rtol=3e-5,atol=3e-6)
                    report[base][key] = float(abs(v-z[key]).max())
            names.extend([path.name,"log-"+base+".json"])
    hashes = {"-".join(k):sha(ROOT/"runtime/multi"/("-".join(k)+".npz"))
              for k in prev["train"]+prev["validation"]}
    for n in names:
        shutil.copyfile(RUN/n,PUB/n)
    save_json(PUB/"training.json",dict(parity=report,inputs=hashes))
    print("Exported",len(report),"max error",max(max(x.values()) for x in report.values()))


if __name__=="__main__":
    main()
