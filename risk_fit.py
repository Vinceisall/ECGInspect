"""Fit bootstrap members on v0.9 development data. No later labels."""
import csv
from confirm import ROOT, save_json, require, sha
from transfer_fit import source, fit, DBS, fit_exponent, np
from transfer_model import PROFILE
from risk_model import SEED, B, conformal_cut, read_config

RUN=ROOT/"runtime/risk"


def calibrate():
    folder=ROOT/"transfer"
    require(sha(folder/"records.csv")==read_config(folder/"receipt.json")["results"]["records.csv"],
            "Historical records changed")
    with (folder/"records.csv").open(encoding="utf8") as f:
        rows=list(csv.DictReader(f))
    first={}
    for r in rows:
        if r["method"]=="adaptive":
            first.setdefault(r["subject"],r)
    # Only whole 30-minute blocks are eligible for the total count target.
    eligible=sorted(s for s,r in first.items() if int(r["valid"])==180)
    sample=sorted(np.random.default_rng(SEED).choice(eligible,size=40,replace=False).tolist())
    mu=np.array([float(first[s]["total"]) for s in sample])
    y=np.array([int(first[s]["actual"]) for s in sample])
    err=np.abs(y-mu)
    return dict(subjects=sample,scaled=conformal_cut(err/np.sqrt(1+mu)),plain=conformal_cut(err))


def train():
    calibration=calibrate()
    data={db:source(db) for db in DBS}
    rng=np.random.default_rng(SEED)
    members=[]
    for j in range(B):
        sampled=[]
        for db in DBS:
            v=data[db]
            ix=rng.integers(0,len(v[0]),len(v[0]))
            sampled.append(tuple(col[ix] for col in v))
        x,y=[np.concatenate(a) for a in list(zip(*sampled,strict=True))[:2]]
        model=fit(sampled,True,read_config(PROFILE)["penalty"],fit_exponent(x,y))
        members.append({name:model[name] for name in ("mean","std","exponent","weights")})
    RUN.mkdir(parents=True,exist_ok=True)
    save_json(RUN/"bundle.json",dict(**calibration,seed=SEED,members=members))
    print("Fitted",len(members),calibration["scaled"],calibration["plain"])


if __name__=="__main__":
    train()
