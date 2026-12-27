"""Post hoc paired transitions. No retraining, no changes to the primary analysis."""
from multi_predict import RUN, LOCK, sha, read, require, np, fingerprint, ROOT
from multi_study import reference, SCENES, ranked, paired, save_json, table


def audit(r):
    scenes = {}
    for name in SCENES:
        with np.load(RUN/f"{r}-{name}.npz") as f:
            d = dict(f)
        require(fingerprint(d)==read(LOCK)["records"][r][name],"Prediction mismatch")
        y,valid,gaps = reference(("st",r,12),d["primary"])
        scenes[name] = y,valid & (gaps<=5)
    a,ok = scenes["natural"]
    b,support = scenes["mixed"]
    require(np.array_equal(ok,support),"Annotation support changed")
    new = (a==0)&(b>0)&ok
    lost = (a>0)&(b==0)&ok
    exposed = d["mask"]>0
    row = dict(record=r,incident=int(new.sum()),injected=int((new&exposed).sum()),
               resolved=int(lost.sum()),previous=int(((a>0)&exposed&ok).sum()),
               remains=int(((a>0)&(b>0)&exposed&ok).sum()))
    d["noise"] = 1.-d["prob"][:,0]
    for m in ("noise","joint","bands","spectral","legacy"):
        chosen = ranked(d[m])[:18]
        row[m] = int((new&exposed)[chosen].sum())
        row[m+"_affected"] = int(((b>0)&ok)[chosen].sum())
    return row


def summarize(rows):
    ids = [r["record"] for r in rows]
    col = lambda k:np.array([int(r[k]) for r in rows])
    return dict(totals={k:int(col(k).sum()) for k in rows[0] if k!="record"},
                vs_noise=paired(ids,col("joint")-col("noise"),col("injected")),
                vs_bands=paired(ids,col("joint")-col("bands"),col("injected")))


if __name__=="__main__":
    require(sha(LOCK)==read(RUN/"summary.json")["lock"],"Inconsistent lock")
    rows = [audit(r) for r in read(LOCK)["records"]]
    table(RUN/"transitions.csv",rows)
    report = dict(analysis="post hoc",lock=sha(LOCK),source=sha(ROOT/"multi_audit.py"),
                  table=sha(RUN/"transitions.csv"),results=summarize(rows))
    save_json(RUN/"transitions.json",report)
    print(report["results"])
