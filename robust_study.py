"""Paired, subject-clustered comparison. Inputs are checked before scoring."""
from functools import lru_cache
from robust_predict import (LOCK,RUN,ROOT,MODELS,ARMS,SEEDS,SCENES,START,sources,inputs,read,now,
                            np,sha,save_json,require,fingerprint)
from robust_data import edb, st, wfdb, FS, STEP, N
from confirm import BEATS, exclusions, evaluate_events, table
from transfer_study import support
from deep_audit import gaps
from ood_study import auc

BUDGETS = (9,18,36)
BLOCK = N*STEP


def reference(db,rid):
    path = edb.DATA if db=="edb" else st.src.DATA
    begin = START[db]*BLOCK
    ann = wfdb.rdann(str(path/rid),"atr",sampto=(START[db]*1800+1860)*250)
    ann.sample = np.rint(ann.sample.astype(float)*FS/250).astype(int)
    beats = np.array([s for s,t in zip(ann.sample,ann.symbol,strict=True) if t in BEATS],int)-begin
    regions = [(max(0,l-begin),min(BLOCK,r-begin)) for l,r in exclusions(ann,begin+BLOCK)
               if l<begin+BLOCK and r>begin]
    return beats,regions,support(beats,regions)&(gaps(beats)<=5)


def order(scores):
    require(scores.shape==(N,) and np.isfinite(scores).all(),"Invalid scores")
    return np.argsort(-scores,kind="stable")


def measure(db,rid,d,ref):
    beats,regions,valid = ref
    mask = d["mask"]
    require(np.bincount(mask).tolist()==[150,10,10,10],"Bad injection")
    rows = []
    for name in SCENES:
        pre = name+"_"
        fn,fp = evaluate_events(beats,d[pre+"p"],BLOCK,regions)
        y = (fn+fp)*valid
        if name=="original":
            base = y
        injected = (mask>0)&valid&(name!="original")
        new = injected & (base==0) & (y>0)
        safe = injected & (base==0) & (y==0)
        row = dict(db=db,record=rid,person=edb.person(rid) if db=="edb" else rid[:-1],
                   scene=name,valid=int(valid.sum()),events=int(y.sum()),affected=int((y>0).sum()),
                   incident=int(new.sum()),stable=int(safe.sum()),exposed=int(injected.sum()))
        for j in range(1,4):
            row["incident_"+str(j)] = int((new&(mask==j)).sum())
        for m in MODELS:
            score = d[pre+m].astype(float)
            ranks = order(score)
            row[m+"_ae"] = float(abs(y[valid]-score[valid]).sum())
            row[m+"_drift"] = float(abs(score[safe]-d["original_"+m][safe]).sum())
            row[m+"_stable"] = int(safe[ranks[:18]].sum())
            for k in BUDGETS:
                sel = ranks[:k]
                row[f"{m}_events{k}"] = int(y[sel].sum())
                row[f"{m}_incident{k}"] = int(new[sel].sum())
            for j in range(1,4):
                row[f"{m}_kind{j}"] = int((new&(mask==j))[ranks[:18]].sum())
            if m in ARMS:
                for tag in ("aligned","control"):
                    delta = d[pre+m+"_"+tag] if name!="original" else np.zeros(N)
                    row[m+"_"+tag] = float(delta[safe].sum())
                    row[m+"_"+tag+"_new"] = float(delta[new].sum())
                for seed,scores in zip(SEEDS,d[pre+m+"_seeds"],strict=True):
                    chosen = order(scores)[:18]
                    row[f"{m}_seed{seed}"] = int(new[chosen].sum())
                    row[f"{m}_orig{seed}"] = int(y[chosen].sum())
            if m!="single":
                prob = d[pre+m+"_prob"]
                noise = 1.-prob[:,0]
                row[m+"_noise"] = int((mask[order(noise)[:30]]>0).sum()) if name!="original" else 0
                row[m+"_auc"] = auc(noise[mask==0],noise[mask>0]) if name!="original" else 0.
                truth = mask if name!="original" else np.zeros_like(mask)
                cm = np.bincount(truth*4+prob.argmax(1),minlength=16)
                row.update({f"{m}_cm{i}":int(c) for i,c in enumerate(cm)})
        rows.append(row)
    return rows


@lru_cache(maxsize=4)
def draws(groups):
    """Shared resampling weights. Resample subjects within each database."""
    rng = np.random.default_rng(74305)
    parts = []
    for db in sorted({k[0] for k in groups}):
        n = sum(g[0]==db for g in groups)
        parts.append(rng.multinomial(n,np.full(n,1/n),size=10000))
    return np.column_stack(parts).astype(float)


def paired(rows,diff,counts):
    keys = [(r["db"],r["person"]) for r in rows]
    groups = tuple(sorted(set(keys)))
    idx = [groups.index(k) for k in keys]
    a,b = [np.bincount(idx,weights=v,minlength=len(groups)) for v in (diff,counts)]
    samples = draws(groups)@np.column_stack((a,b))
    usable = samples[:,1]>0
    ratios = samples[usable,0]/samples[usable,1]
    ok = b<b.sum()
    leave = (a.sum()-a[ok])/(b.sum()-b[ok])
    return dict(delta=float(a.sum()/b.sum()) if b.sum() else None,groups=len(groups),
                contributing=int((b>0).sum()),positive=int((a>0).sum()),negative=int((a<0).sum()),
                ci=np.quantile(ratios,[.025,.975]).tolist() if len(ratios) else None,
                replicates=int(usable.sum()),leave=[float(leave.min()),float(leave.max())] if len(leave) else None)


def summarize(rows):
    col = lambda k:np.array([float(r[k]) for r in rows])
    total = lambda k:int(col(k).sum())
    mixed = rows[0]["scene"]!="original"
    report = {k:total(k) for k in ("valid","affected","events","incident","stable","exposed")}
    report["types"] = [total(f"incident_{j}") for j in range(1,4)]
    metrics = {}
    for m in MODELS:
        v = dict(mae=float(col(m+"_ae").sum()/report["valid"]),
                 events=[total(f"{m}_events{k}") for k in BUDGETS],
                 incident=[total(f"{m}_incident{k}") for k in BUDGETS],
                 stable=total(m+"_stable"),
                 drift=float(col(m+"_drift").sum()/report["stable"]) if report["stable"] else None,
                 types=[total(f"{m}_kind{j}") for j in range(1,4)])
        if m in ARMS:
            for tag in ("aligned","control"):
                v[tag] = float(col(m+"_"+tag).sum()/report["stable"]) if report["stable"] else None
                v[tag+"_new"] = float(col(m+"_"+tag+"_new").sum()/report["incident"]) if report["incident"] else None
            v["seeds"] = [total(f"{m}_seed{s}" if mixed else f"{m}_orig{s}") for s in SEEDS]
        if m!="single" and mixed:
            cm = np.array([total(f"{m}_cm{i}") for i in range(16)]).reshape(4,4)
            v.update(noise=total(m+"_noise"),auc=float(col(m+"_auc").mean()),confusion=cm.tolist(),
                     macro=float(np.mean(2*cm.diagonal()/(cm.sum(0)+cm.sum(1)))))
        metrics[m] = v
    report["metrics"] = metrics
    key = "incident" if mixed else "events"
    a,b,c,d = [col(m+"_"+key+"18") for m in ("joint","project","pair","both")]
    effects = dict(primary=d-a,projection=((b-a)+(d-c))/2,pairing=((c-a)+(d-b))/2,
                   interaction=d-b-c+a,vs_single=d-col("single_"+key+"18"),
                   vs_previous=d-col("oldjoint_"+key+"18"))
    report["effects"] = {n:paired(rows,v,col(key)) for n,v in effects.items()}
    report["mae_change"] = paired(rows,col("both_ae")-col("joint_ae"),col("valid"))
    if mixed:
        report["representation"] = paired(rows,col("both_aligned")-col("joint_aligned"),col("stable"))
        report["drift_change"] = paired(rows,col("both_drift")-col("joint_drift"),col("stable"))
        report["coverage_change"] = paired(rows,col("both_events18")-col("joint_events18"),col("events"))
    return report


def analyze(rows):
    return {db:{scene:summarize([r for r in rows if r["scene"]==scene and (db=="all" or db==r["db"])])
                for scene in SCENES} for db in ("all",*START)}


def main():
    lock = read(LOCK)
    files = inputs()
    ids = [(db,rid) for db,obj in files.items() for rid in obj["records"]]
    require(lock["inputs"]==files and sources()==lock["sources"] and
            list(lock["records"])==[r for db,r in ids],"Unexpected configuration")
    cache = {}
    for _,rid in ids:
        with np.load(RUN/f"pred-{rid}.npz") as f:
            cache[rid] = dict(f)
        require(fingerprint(cache[rid])==lock["records"][rid],"Prediction mismatch")
    edb.files(labels=True)
    st.src.files(labels=True)
    rows = []
    for db,rid in ids:
        rows.extend(measure(db,rid,cache[rid],reference(db,rid)))
    table(RUN/"paired.csv",rows)
    report = analyze(rows)
    save_json(RUN/"summary.json",dict(utc=now(),lock=sha(LOCK),table=sha(RUN/"paired.csv"),results=report))
    for scene,v in report["all"].items():
        print(scene,v["incident"],v["effects"]["primary"],v["drift_change"] if scene!="original" else "")


if __name__=="__main__":
    main()
