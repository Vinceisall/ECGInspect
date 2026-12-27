"""Score the separate follow-up, with input shift and shared misses as separate endpoints."""
from guard_predict import RUN, LOCK, read, sha, ROOT, NOISE, signals, configuration, st
from ood_study import (reference, order, auc, paired, np, require, fingerprint, save_json,
                       table, now, divide)

RULES = ("guard","reduced","center","deep","distance","spectral")
SHIFT = ("spectral","distance","deep","rough")


def measure(rid,d):
    y,valid,gaps = reference(("st",rid,10),d["primary"])
    ok = valid & (gaps<=5)
    fail = (y>0)&ok&d["low"]
    row = dict(record=rid,valid=int(ok.sum()),events=int(fail.sum()),actual=int(y[ok].sum()),
               candidates=int(d["low"].sum()),slots=min(18,int(d["low"].sum())))
    for m in RULES:
        idx = order(d[m],d["low"])[:18]
        row[m] = int(fail[idx].sum())
    mask = d["mask"]
    require(np.bincount(mask).tolist()==[150,10,10,10],"Unexpected artifact allocation")
    for m in SHIFT:
        x = d["shift_"+m]
        row[m+"_hits"] = int(np.count_nonzero(mask[np.argsort(-x,kind="stable")[:30]]))
        for j,name in enumerate(NOISE,1):
            row[m+"_"+name] = auc(x[mask==0],x[mask==j])
    return row


def summarize(rows):
    ids = [r["record"] for r in rows]
    col = lambda k:np.array([float(r[k]) for r in rows])
    report = {k:int(col(k).sum()) for k in ("valid","actual","events","slots","candidates")}
    report["methods"] = {m:dict(hit=int(col(m).sum()),recall=divide(col(m).sum(),report["events"]))
                         for m in RULES}
    for m in ("reduced","center","deep","distance"):
        report["vs_"+m] = paired(ids,col("guard")-col(m),col("events"))
    report["shift"] = {m:{**{n:col(m+"_"+n).mean() for n in NOISE},
                          "hits":int(col(m+"_hits").sum())} for m in SHIFT}
    report["paired"] = {n:paired(ids,col("spectral_"+n)-col("distance_"+n),
                                 np.ones(len(rows))) for n in NOISE}
    return report


def main():
    lock = read(LOCK)
    require(lock["sources"]==configuration() and lock["signals"]==signals() and
            list(lock["signals"])==list(lock["records"]),"Follow-up mismatch")
    cache = {}
    for rid,h in lock["records"].items():
        with np.load(RUN/("follow-"+rid+".npz")) as f:
            cache[rid] = dict(f)
        require(fingerprint(cache[rid])==h,"Prediction mismatch")
    st.files(labels=True)
    rows = [measure(rid,d) for rid,d in cache.items()]
    table(RUN/"followup.csv",rows)
    save_json(RUN/"followup.json",dict(utc=now(),lock=sha(LOCK),scorer=sha(ROOT/"guard_study.py"),
              table=sha(RUN/"followup.csv"),results=summarize(rows)))
    print("Scored",len(rows))


if __name__=="__main__":
    main()
