"""Fit distances on 111 training records and set thresholds on 27 validation records."""
import json
from confirm import ROOT, save_json, require, sha
from wave_data import cache_path
from ood_model import extract, distances, roughness, MODELS, PUB, np

OUT = ROOT/"runtime/ood"


def fit(v):
    if v.ndim!=2 or len(v)<2 or not np.isfinite(v).all():
        raise ValueError("Expected a finite feature matrix")
    mean = v.mean(0)
    scale = np.maximum(v.std(0),1e-6)
    z = (v-mean)/scale
    cov = z.T@z/len(z)
    reg = .9*cov+.1*np.eye(v.shape[1])
    transform = np.linalg.inv(np.linalg.cholesky(reg)).T
    cfg = dict(mean=mean.tolist(),scale=scale.tolist(),transform=transform.tolist())
    a,b = distances(v,cfg)
    require(np.median(a)>0 and np.median(b)>0, "Degenerate embedding")
    return {**cfg, "median":float(np.median(a)), "diagonal":float(np.median(b))}


def load(pairs):
    batches = []
    for pair in pairs:
        with np.load(cache_path(*pair)) as f:
            batches.append(f["channels"])
    return np.concatenate(batches)


def main():
    split = json.loads((ROOT/"wave/training.json").read_bytes())
    train,val = split["train"],split["validation"]
    require(len(train)==111 and len(val)==27 and not set(map(tuple,train))&set(map(tuple,val)),
            "Check development split")
    x,y = load(train),load(val)
    cfgs, dv, dg = [], [], []
    for path in MODELS:
        ref = fit(extract(x,path)[1])
        cfgs.append(dict(ref, weights=sha(path)))
        a,b = distances(extract(y,path)[1],ref)
        dv.append(a/ref["median"])
        dg.append(b/ref["diagonal"])
        print(path.name, flush=True)
    values = dict(distance=np.mean(dv,axis=0),diagonal=np.mean(dg,axis=0),first=dv[0],rough=roughness(y))
    cut = {k:float(np.quantile(v,.95)) for k,v in values.items()}
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/"profile.json"
    obj = dict(networks=cfgs,cut=cut,train=len(x),validation=len(y),split=sha(ROOT/"wave/training.json"))
    path.write_text(json.dumps(obj,allow_nan=False,separators=(",",":"))+"\n",encoding="utf8",newline="\n")
    print(cut)


if __name__=="__main__":
    main()
