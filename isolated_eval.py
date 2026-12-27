"""Second, exploratory classification study at 3 dB. Reads no reference beats."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from robust_data import edb, PUB, ROOT, RUN, np, wfdb, resample_poly, FS, STEP, N, require
from multi_data import challenge, detect, nst_noise
from robust_predict import weights, infer, read, fingerprint, sha, now, save_json
from isolated_model import classify, parameters, HEADS, design, spectral_signal, frozen
from multi_model import forward
from ood_study import auc
from confirm import table

LOCK = RUN/"isolation-lock.json"
MODES = ("joint","both","oldjoint",*HEADS)


def sources():
    paths = ["isolated_train.py","isolated_eval.py","isolated_model.py","robust/isolation.md",
             "robust/isolated.json","robust/prediction-lock.json"]
    primary = read(PUB/"prediction-lock.json")["sources"]
    require(all(sha(ROOT/k)==v for k,v in primary.items()),"Changed sources")
    return {n:sha(ROOT/n) for n in paths}


def eligible():
    nst_noise.files()
    return {r:sha(edb.DATA/(r+".dat")) for r in edb.files()}


def predict(task):
    seq,rid = task
    x = wfdb.rdrecord(str(edb.DATA/rid),channels=[0],sampfrom=5400*250,sampto=7200*250)
    require(x.fs==250,"Sampling mismatch")
    x = resample_poly(x.p_signal[:,0],FS,250)
    noisy,_ = challenge(x,"test",600+seq)
    signal = x+(noisy-x)*10**.15
    _,ch,spec = detect(signal)
    s = spectral_signal(signal,N)
    r,h = frozen(ch,spec)
    flipped = ch.copy()
    flipped[:,0] *= -1
    independent = np.mean([(forward(ch,spec,p)[0]+forward(flipped,spec,p)[0])*.5
                           for p in weights("single")],axis=0)
    require(np.array_equal(r,independent),"Count model changed")
    data = dict(rate=r,reference=independent)
    for m in MODES:
        if m in HEADS:
            data[m] = classify(design(m,h,s),parameters()[m])
        else:
            data[m] = infer(ch,spec,weights(m))[1]
    np.savez(RUN/f"iso-{rid}.npz",**data)
    return fingerprint(data)


def freeze():
    require(not LOCK.exists(),"Already sealed")
    config,records = sources(),eligible()
    hashes = {}
    with ProcessPoolExecutor(5) as pool:
        for r,v in zip(records,pool.map(predict,enumerate(records)),strict=True):
            hashes[r] = v
            if len(hashes)%10==0:
                print(len(hashes),flush=True)
    require(config==sources() and records==eligible(),"Changed input")
    save_json(LOCK,dict(utc=now(),sources=config,files=records,hashes=hashes))


def labels(seq):
    # Replay the position draw, independently from the saved predictions.
    rng = np.random.default_rng(73100+2000+600+seq)
    mask = np.zeros(N,int)
    mask[rng.choice(N,(3,10),replace=False)] = np.arange(1,4)[:,None]
    return mask


def f1(cm):
    den = cm.sum(-1)+cm.sum(-2)
    return (2*np.diagonal(cm,axis1=-2,axis2=-1)/np.maximum(1,den)).mean(-1)


def summarize(rows):
    people = sorted({r["person"] for r in rows})
    rng = np.random.default_rng(74318)
    weights = rng.multinomial(len(people),np.full(len(people),1/len(people)),size=10000)
    result,rep = {},{}
    for m in MODES:
        by_person = np.zeros((len(people),16),int)
        subset = [r for r in rows if r["model"]==m]
        for v in subset:
            by_person[people.index(v["person"])] += [int(v[f"c{i}"]) for i in range(16)]
        cm = by_person.sum(0).reshape(4,4)
        rep[m] = f1((weights@by_person).reshape(-1,4,4))
        result[m] = dict(confusion=cm.tolist(),macro=float(f1(cm)),hits=sum(int(v["hits"]) for v in subset),
                         auc=float(np.mean([float(v["auc"]) for v in subset])))
    delta = rep["isolated"]-rep["joint"]
    return dict(people=len(people),models=result,
                difference=result["isolated"]["macro"]-result["joint"]["macro"],
                ci=np.quantile(delta,[.025,.975]).tolist())


def score():
    stamp = read(LOCK)
    require(sources()==stamp["sources"] and eligible()==stamp["files"] and
            list(stamp["hashes"])==list(stamp["files"]),"Sources changed")
    rows = []
    for seq,(rid,digest) in enumerate(stamp["hashes"].items()):
        with np.load(RUN/f"iso-{rid}.npz") as z:
            d = dict(z)
        require(fingerprint(d)==digest and np.array_equal(d["rate"],d["reference"]),"Bad predictions")
        mask = labels(seq)
        for m in MODES:
            prob = d[m]
            cm = np.bincount(mask*4+prob.argmax(1),minlength=16)
            noise = 1.-prob[:,0]
            row = dict(record=rid,person=edb.person(rid),model=m,
                       hits=int((mask[np.argsort(-noise,kind="stable")[:30]]>0).sum()),
                       auc=auc(noise[mask==0],noise[mask>0]))
            rows.append(row|{f"c{i}":int(c) for i,c in enumerate(cm)})
    table(RUN/"isolation.csv",rows)
    result = summarize(rows)
    save_json(RUN/"isolation.json",dict(utc=now(),lock=sha(LOCK),table=sha(RUN/"isolation.csv"),
                                        identical=len(stamp["files"])*N*20,results=result))
    print(result)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("predict","score"))
    (freeze if parser.parse_args().stage=="predict" else score)()
