"""Make predictions on both cohorts and seal the inputs before the label pass."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import time
import numpy as np
from cost_model import ROOT, RUN, PUB, SEEDS, MODELS, predict, paths
from cost_input import verify, CONFIG
from confirm import require, now, fingerprint, save_json, sha, environment
from transfer_study import read

LOCK = RUN/"prediction-lock.json"


def sources():
    files = ["cost_"+k+".py" for k in ("model","input","fetch","train","export","predict","study")]
    files += ["rank_later_train.py","rank_train.py","rank_model.py","rank_later_input.py",
              "rank_later_fetch.py","rank_input.py","rank_fetch.py","multi_model.py","multi_data.py",
              "multi_train.py","wave_infer.py","wave_data.py","wave_train.py","wave_features.py",
              "confirm.py","prepare.py","transfer_study.py","ltst_fetch.py","ltaf_fetch.py",
              "guard_model.py","deep_audit.py","robust_study.py","robust/training.json",
              "wave/training.json","cost/plan.md","cost/parity.json"]
    files += [f"cost/history-{i}.json" for i in SEEDS]
    files += [p.relative_to(ROOT).as_posix() for m in MODELS for p in paths(m)]
    return {n:sha(ROOT/n) for n in files}


def infer(task):
    key,h = task
    with np.load(RUN/("input-"+key+".npz")) as z:
        d = dict(z)
    require(fingerprint(d)==h,"Unverified input")
    pred = predict(d["channels"],d["spec"])
    require(all(v.shape==(3,180) and np.isfinite(v).all() for v in pred.values()),"Invalid prediction")
    pred["primary"] = d["primary"]
    np.savez(RUN/("pred-"+key+".npz"),**pred)
    return fingerprint(pred)


def main(wait):
    require(not LOCK.exists(),"Already sealed")
    until = time.monotonic()+wait
    cfg = sources()
    inputs,hashes = {},{}
    with ProcessPoolExecutor(4) as pool:
        for db in ("af","st"):
            while not (RUN/(db+".json")).exists():
                require(time.monotonic()<until,"Inputs not ready")
                time.sleep(5)
            inputs[db] = stamp = verify(db)
            if (PUB/LOCK.name).exists():
                require(stamp["signals"]==read(PUB/LOCK.name)["inputs"][db]["signals"],"Unexpected ranges")
            for j,(key,h) in enumerate(zip(stamp["blocks"],pool.map(infer,stamp["blocks"].items()),strict=True),1):
                hashes[key] = h
                if j%20==0:
                    print(db,j,flush=True)
    require(cfg==sources() and inputs=={db:verify(db) for db in CONFIG},"Input drift")
    save_json(LOCK,dict(utc=now(),env=environment(),sources=cfg,inputs=inputs,records=hashes))
    print(sha(LOCK))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait",type=int,default=0)
    main(parser.parse_args().wait)
