"""Supplementary scale check using existing per-record sums, without refitting."""
import csv
from robust_study import RUN, START, SCENES, ARMS, draws, np, save_json, read, sha, ROOT, require


def compare(rows,tag):
    keys = [(r["db"],r["person"]) for r in rows]
    groups = tuple(sorted(set(keys)))
    index = [groups.index(k) for k in keys]
    weights = draws(groups)
    out,est = {},{}
    for m in ARMS:
        sums = np.column_stack([np.bincount(index,weights=[float(r[m+"_"+k+tag]) for r in rows])
                                for k in ("aligned","control")])
        num,den = sums.sum(0)
        require(den>0,"Insufficient controls")
        out[m] = float(num/den)
        pair = weights@sums
        est[m] = np.divide(pair[:,0],pair[:,1],out=np.full(len(weights),np.nan),where=pair[:,1]>0)
    diff = est["both"]-est["joint"]
    keep = np.isfinite(diff)
    return dict(ratios=out,delta=out["both"]-out["joint"],replicates=int(keep.sum()),
                ci=np.quantile(diff[keep],[.025,.975]).tolist())


def calculate(rows):
    results = {}
    for db in ("all",*START):
        results[db] = {}
        for scene in SCENES[1:]:
            sub = [r for r in rows if r["scene"]==scene and db in ("all",r["db"])]
            results[db][scene] = dict(stable=compare(sub,""),incident=compare(sub,"_new"))
    return results


if __name__=="__main__":
    path = RUN/"paired.csv"
    require(sha(path)==read(RUN/"summary.json")["table"],"Mismatched table")
    with path.open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    save_json(RUN/"distance.json",dict(source=sha(ROOT/"robust_distance.py"),
              table=sha(path),results=calculate(rows)))
