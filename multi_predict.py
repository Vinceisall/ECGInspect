"""Freeze all paired predictions before reading evaluation annotations."""
from concurrent.futures import ProcessPoolExecutor
from scipy.signal import resample_poly
from confirm import ROOT, sha, fingerprint, np, wfdb, FS, N, require, save_json, now
from transfer_study import read
from multi_model import SEEDS, ARMS, PUB, predict
from multi_data import challenge, detect, RUN, nst_noise
from wave_infer import symmetric
from guard_model import spectral
import multi_fetch
import ltst_fetch as st

LOCK = RUN/"prediction-lock.json"


def sources():
    paths = ["multi_"+s+".py" for s in ("data","train","export","fetch","model","predict","study")]
    paths += ["multi/"+n for n in ("plan.md","parity.json","inputs.json")]
    paths += [f"multi/history-{s}.json" for s in SEEDS]
    paths += [f"multi/{a}-{s}.json" for s in SEEDS for a in ARMS]
    paths += ["ood/noise.json","wave/training.json","wave/wave.json","wave_infer.py",
              "guard_model.py","wave_data.py","wave_features.py","wave_train.py","confirm.py",
              "prepare.py","nst_noise.py","ltst_fetch.py","ood_study.py","transfer_study.py",
              "deep_audit.py","study.py"]
    return {p:sha(ROOT/p) for p in paths}


def signals():
    nst_noise.files()
    past = [read(ROOT/p)["signals"] for p in ("risk/prediction-lock.json","deep/prediction-lock.json",
                                              "ood/prediction-lock.json","ood/followup-lock.json")]
    files = {r:sha(multi_fetch.DATA/(r+".dat")) for r in multi_fetch.files()}
    for r,h in files.items():
        require(h not in {d[r] for d in past}|{sha(st.DATA/(r+".dat"))},"Repeated range")
    return files


def waveform(rid):
    rec = wfdb.rdrecord(str(multi_fetch.DATA/rid),sampto=1800*st.RATE,channels=[0])
    require(rec.fs==st.RATE and rec.sig_len==1800*st.RATE,"Short recording")
    return resample_poly(rec.p_signal[:,0],FS,st.RATE)


def estimate(x):
    p,ch,spec = detect(x)
    out = dict(primary=p,legacy=symmetric(ch).sum((1,2)),spectral=spectral(x,N)[0])
    for arm in ARMS:
        rates,prob,by_seed = predict(ch,spec,arm)
        out[arm] = rates.sum((1,2))
        for s,m in zip(SEEDS,by_seed,strict=True):
            out[f"{arm}_{s}"] = m.sum((1,2))
        if arm=="joint":
            out["prob"] = prob
            out["rates"] = rates
    return out


def process(task):
    seq,rid = task
    x = waveform(rid)
    altered,labels = challenge(x,"test",seq)
    hashes = {}
    for name,signal in (("natural",x),("mixed",altered)):
        data = estimate(signal)
        data["mask"] = labels if name=="mixed" else np.zeros_like(labels)
        np.savez(RUN/f"{rid}-{name}.npz",**data)
        hashes[name] = fingerprint(data)
    return hashes


def main():
    RUN.mkdir(parents=True,exist_ok=True)
    require(not LOCK.exists(),"Already frozen")
    cfg,files = sources(),signals()
    if (PUB/LOCK.name).exists():
        require(files==read(PUB/LOCK.name)["signals"],"ST inputs changed")
    records = {}
    with ProcessPoolExecutor(5) as pool:
        for rid,h in zip(files,pool.map(process,enumerate(files)),strict=True):
            records[rid] = h
            if len(records)%10==0:
                print(len(records),flush=True)
    require(cfg==sources() and files==signals(),"Changed sources")
    save_json(LOCK,dict(utc=now(),sources=cfg,signals=files,records=records))
    print(sha(LOCK))


if __name__=="__main__":
    main()
