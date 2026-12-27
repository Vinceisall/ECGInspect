"""Locally replay both concordant and discordant detector outcomes."""
from multi_predict import RUN, PUB, LOCK, signals, sha, read, waveform, fingerprint, require, np, challenge
from multi_study import reference, save_json, ranked, CLASSES
from scipy.signal import resample_poly


def main():
    lock = read(LOCK)
    require(lock["signals"]==signals(),"Sources changed")
    cases = {}
    for seq,rid in enumerate(lock["records"]):
        with np.load(RUN/f"{rid}-mixed.npz") as f:
            d = dict(f)
        require(fingerprint(d)==lock["records"][rid]["mixed"],"Invalid predictions")
        y,valid,gaps = reference(("st",rid,12),d["primary"])
        for i in np.flatnonzero(valid & (gaps<=5) & (d["mask"]>0)):
            kind = int(d["mask"][i])
            key = CLASSES[kind]+("-error" if y[i] else "-ok")
            if key in cases:
                continue
            x = waveform(rid)
            mix,labels = challenge(x,"test",seq)
            require(np.array_equal(labels,d["mask"]),"Injection mismatch")
            traces = [np.round(resample_poly(a[i*3600:(i+1)*3600],1,2),4).tolist() for a in (x,mix)]
            cases[key] = dict(record=rid,index=int(i),kind=kind,actual=int(y[i]),
                              noise=int(ranked(1.-d["prob"][:,0]).tolist().index(i)+1),
                              count=int(ranked(d["joint"]).tolist().index(i)+1),
                              predicted=float(d["joint"][i]),traces=traces)
        if len(cases)==6:
            break
    published = read(PUB/LOCK.name)
    same = all(lock[k]==published[k] for k in ("signals","sources","records"))
    save_json(RUN/"cases.json",dict(lock=sha(PUB/LOCK.name if same else LOCK),
                                    cases=list(cases.values())))
    print(list(cases))


if __name__=="__main__":
    main()
