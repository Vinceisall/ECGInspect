"""Audit error capture separately from simulated injection localization."""
from multi_predict import (ROOT, RUN, PUB, ARMS, SEEDS, LOCK, sources, signals, sha, read,
                           np, N, require, fingerprint, save_json, now, st)
from ood_study import reference, paired, auc, divide, table

SCENES = ("natural","mixed")
CLASSES = ("none","bw","ma","em")
BUDGETS = (18,9,36)
METHODS = (*ARMS,"legacy",*(f"{a}_{s}" for s in SEEDS for a in ARMS),"noise")


def ranked(score):
    return np.argsort(-score,kind="stable")


def measure(rid,name,d):
    y,valid,gaps = reference(("st",rid,12),d["primary"])
    ok = valid & (gaps<=5)
    events = y*ok
    labels = d["mask"]
    if name=="mixed":
        require(np.bincount(labels).tolist()==[150,10,10,10],"Wrong assignment")
    else:
        require(not labels.any(),"Unexpected injection")
    d["noise"] = 1.-d["prob"][:,0]
    ranks = {m:ranked(d[m]) for m in (*METHODS,"spectral")}
    row = dict(record=rid,condition=name,valid=int(ok.sum()),errors=int(events.sum()),
               affected=int((events>0).sum()))
    for m in METHODS:
        if m!="noise":
            row[m+"_ae"] = float(abs(y[ok]-d[m][ok]).sum())
        for k in BUDGETS:
            row[f"{m}_{k}"] = int(events[ranks[m][:k]].sum())
    for j,kind in enumerate(CLASSES):
        sub = labels==j
        row[kind+"_total"] = int(events[sub].sum())
        row[kind+"_affected"] = int((events[sub]>0).sum())
        row[kind+"_valid"] = int(ok[sub].sum())
        for m in ARMS:
            row[m+"_"+kind] = int((events*sub)[ranks[m][:18]].sum())
    view = dict(record=rid,labels=labels.tolist(),prediction=d["prob"].argmax(1).tolist(),
                ranks={m:ranks[m].tolist() for m in (*ARMS,"legacy","noise","spectral")})
    if name=="mixed":
        for m in ("noise","spectral"):
            row[m+"_hits"] = int(np.count_nonzero(labels[ranks[m][:30]]))
            row[m+"_auc"] = auc(d[m][labels==0],d[m][labels>0])
            for j,kind in enumerate(CLASSES[1:],1):
                row[m+"_hits_"+kind] = int((labels[ranks[m][:30]]==j).sum())
    return row,view


def comparisons(rows):
    ids = [r["record"] for r in rows]
    col = lambda k:np.array([float(r[k]) for r in rows])
    total = lambda k:int(col(k).sum())
    errors = col("errors")
    out = dict(valid=total("valid"),errors=total("errors"),affected=total("affected"))
    out["mae"] = {m:divide(col(m+"_ae").sum(),out["valid"]) for m in METHODS if m!="noise"}
    for k in BUDGETS:
        hits = {m:total(f"{m}_{k}") for m in METHODS}
        delta = {a+"_vs_"+b:paired(ids,col(f"{a}_{k}")-col(f"{b}_{k}"),errors)
                 for a,b in (("joint","bands"),("bands","aug"),("aug","plain"),
                             ("joint","plain"),("joint","legacy"))}
        out[str(k)] = dict(hits=hits,delta=delta)
    out["strata"] = {kind:{m:total(m+"_"+kind) for m in ARMS} |
                     {k:total(kind+"_"+k) for k in ("valid","total","affected")} for kind in CLASSES}
    return out


def localization(rows,views):
    col = lambda k:np.array([float(r[k]) for r in rows])
    ids = [r["record"] for r in rows]
    cm = np.zeros((4,4),dtype=int)
    for v in views:
        np.add.at(cm,(v["labels"],v["prediction"]),1)
    f1 = 2*cm.diagonal()/(cm.sum(0)+cm.sum(1))
    out = dict(confusion=cm.tolist(),f1=f1.tolist(),macro=float(f1.mean()))
    for m in ("noise","spectral"):
        out[m] = dict(hits=int(col(m+"_hits").sum()),auc=col(m+"_auc").mean(),
                      types=[int(col(m+"_hits_"+k).sum()) for k in CLASSES[1:]])
    out["delta"] = paired(ids,col("noise_hits")-col("spectral_hits"),np.full(len(ids),30))
    out["auc_delta"] = paired(ids,col("noise_auc")-col("spectral_auc"),np.ones(len(ids)))
    return out


def main():
    lock = read(LOCK)
    require(lock["sources"]==sources() and lock["signals"]==signals() and
            list(lock["signals"])==list(lock["records"]),"Input mismatch")
    cache = {}
    for rid,digests in lock["records"].items():
        for name in SCENES:
            with np.load(RUN/f"{rid}-{name}.npz") as f:
                data = dict(f)
            require(fingerprint(data)==digests[name],"Prediction mismatch")
            cache[rid,name] = data
    st.files(labels=True)
    report,views,outputs = {},{},{}
    for name in SCENES:
        rows,views[name] = zip(*(measure(r,name,cache[r,name]) for r in lock["records"]))
        file = RUN/(name+".csv")
        table(file,rows)
        outputs[file.name] = sha(file)
        report[name] = comparisons(rows)
        if name=="mixed":
            report["localization"] = localization(rows,views[name])
    save_json(RUN/"ranks.json",views["mixed"])
    outputs["ranks.json"] = sha(RUN/"ranks.json")
    save_json(RUN/"summary.json",dict(utc=now(),lock=sha(LOCK),outputs=outputs,results=report))
    for name in SCENES:
        print(name,report[name]["errors"],report[name]["18"])
    print(report["localization"])


if __name__=="__main__":
    main()
