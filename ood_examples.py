"""Optional local illustrations. Raw ECG excerpts are never part of the git archive."""
from ood_predict import (RUN, ROOT, LOCK, noise, signal, PART, NOISE, key, sha, require,
                         read, fingerprint, STEP, np, save_json, inputs, DATA, DIGEST, profile)
from ood_study import reference, order


def examples():
    lock = read(LOCK)
    require(inputs()==lock["signals"], "Wrong source signals")
    cut = profile()["cut"]["distance"]
    cases = {k:{} for k in NOISE}
    for rid in PART:
        require(sha(DATA/(rid+".atr"))==DIGEST[rid+".atr"],"Changed reference")
        for name in ("original",*NOISE):
            item = (name,rid,0)
            with np.load(RUN/(key(item)+".npz")) as f:
                d = dict(f)
            require(fingerprint(d)==lock["records"][key(item)],"Prediction mismatch")
            y, ok, gaps = reference(item,d["primary"])
            if name=="original":
                orig, old_y = d,y
                continue
            idx = order(d["distance"],d["low"])
            for action, pool in (("caught",idx[:18]),("missed",idx[18:])):
                # First time, first record among valid cases with newly observed errors.
                keep = pool[ok[pool] & (gaps[pool]<=5) & (y[pool]>0) & (old_y[pool]==0)]
                if action in cases[name] or not len(keep):
                    continue
                i = int(keep.min())
                lo,hi = i*STEP,(i+1)*STEP
                def extract(group,data,target):
                    x = signal((group,rid,0))[lo:hi]
                    p = data["primary"]
                    return dict(values=np.round(x,4).tolist(),peaks=(p[(p>=lo)&(p<hi)]-lo).tolist(),
                                observed=int(target[i]),max_score=float(data["members"][:,i].max()),
                                distance=float(data["distance"][i]))
                cases[name][action] = dict(record=rid,segment=i,rank=int(np.flatnonzero(idx==i)[0]+1),
                    before=extract("original",orig,old_y),after=extract(name,d,y))
    save_json(RUN/"local-cases.json",dict(cut=cut,lock=sha(LOCK),cases=cases))
    print({k:list(v) for k,v in cases.items()})


if __name__=="__main__":
    examples()
