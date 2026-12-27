"""Generate local-only paired waveform examples after scoring."""
from robust_study import SCENES, START, evaluate_events, BLOCK, order, reference, read, LOCK, RUN, sha
from robust_data import PUB, waveform, versions, np, STEP, FS, save_json, require, fingerprint
from scipy.signal import resample_poly


def examples(db,lock):
    cases = {}
    for seq,rid in enumerate(lock["inputs"][db]["records"]):
        with np.load(RUN/f"pred-{rid}.npz") as z:
            d = dict(z)
        require(fingerprint(d)==lock["records"][rid],"Invalid local predictions")
        beats,regions,ok = reference(db,rid)
        y = {s:sum(evaluate_events(beats,d[s+"_p"],BLOCK,regions)) for s in SCENES}
        new = (d["mask"]>0)&ok&(y["original"]==0)&(y["db0"]>0)
        for i in np.flatnonzero(new):
            ranks = {s:[int(order(d[s+"_"+m]).tolist().index(i)+1) for m in ("joint","both")]
                     for s in SCENES}
            a,b = ranks["db0"]
            key = ("both" if b<=18 else "joint") if (a<=18)!=(b<=18) else ("hit" if a<=18 else "miss")
            if key in cases:
                continue
            signals,mask = versions(waveform(db,rid),db,seq)
            require(np.array_equal(mask,d["mask"]),"Wrong stress location")
            lo,hi = i*STEP,(i+1)*STEP
            ticks = lambda p:((p[(p>=lo)&(p<hi)]-lo)/FS).round(4).tolist()
            traces = {s:dict(rank=ranks[s],actual=int(y[s][i]),marks=ticks(d[s+"_p"]),
                            x=np.round(resample_poly(signals[s][lo:hi],1,2),4).tolist()) for s in SCENES}
            cases[key] = dict(record=rid,index=int(i),kind=int(mask[i]),at=START[db]*1800+int(i)*10,
                              ref=ticks(beats),traces=traces,key=key)
        if len(cases)==4:
            break
    return list(cases.values())


if __name__=="__main__":
    lock = read(LOCK)
    require(sha(LOCK)==read(RUN/"summary.json")["lock"],"Missing matching score")
    published = read(PUB/LOCK.name)
    require(all(published[k]==lock[k] for k in ("inputs","sources","records")),"Different run")
    cases = [v for db in START for v in examples(db,lock)]
    save_json(RUN/"cases.json",dict(lock=sha(PUB/LOCK.name),cases=cases))
    print([(v["record"],v["index"],v["key"]) for v in cases])
