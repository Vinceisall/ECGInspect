"""Internal validation diagnostic: continuous mass versus actual hard top-k selections."""
from cost_model import ROOT, PUB, SEEDS, predict, MODELS, THRESHOLD, paths
from cost_swap import EXTRA, extra
from rank_train import inclusion, torch
from transfer_study import read
from confirm import save_json, np, require, sha


def main():
    torch.set_num_threads(1)
    ids = read(ROOT/"wave/training.json")["validation"]
    hashes = read(ROOT/"robust/training.json")["inputs"]
    out = {}
    for db,rid in ids:
        name = f"{db}-{rid}"
        path = ROOT/f"runtime/multi/{name}.npz"
        require(sha(path)==hashes[name],"Changed validation cache")
        with np.load(path) as z:
            x,s,y = z["ch"][0],z["spec"][0],z["y"][0].sum((1,2))
        row = dict(events=int(y.sum()),oracle=int(np.sort(y)[-18:].sum()),methods={})
        for m,v in {**predict(x,s),**extra(x,s)}.items():
            v = v.mean(0)
            p = inclusion(torch.log(torch.tensor(v)+1e-5)).numpy()
            row["methods"][m] = dict(soft=float(p@y),hard=int(y[np.argsort(-v,kind="stable")[:18]].sum()))
        out[name] = row
    aggregate = {}
    for m in (*MODELS,*EXTRA):
        aggregate[m] = {k:sum(r["methods"][m][k] for r in out.values()) for k in ("hard","soft")}
        aggregate[m]["dense"] = sum(r["methods"][m]["hard"] for r in out.values() if r["events"]>=THRESHOLD)
    weights = [p for m in MODELS for p in paths(m)]+[PUB/f"{m}-{i}.json" for m in EXTRA for i in SEEDS]
    save_json(PUB/"validation.json",dict(rows=out,methods=aggregate,source=sha(ROOT/"cost_validation.py"),
              weights={p.relative_to(ROOT).as_posix():sha(p) for p in weights}))
    print(aggregate)


if __name__=="__main__":
    main()
