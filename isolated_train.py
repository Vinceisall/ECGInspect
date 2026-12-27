"""No retraining of the QRS error predictors. No external inputs."""
from concurrent.futures import ProcessPoolExecutor
from multi_data import split, training_ids, RUN as DATA, wfdb, FS, challenge, SOURCES, resample_poly
from robust_data import PUB, RUN, save_json, np, require, sha, ROOT
from isolated_model import spectral_signal, frozen, HEADS, SEEDS, design, classify


def pair(task):
    seq,(db,rid) = task
    root,rate = SOURCES[db]
    x = wfdb.rdrecord(str(root/rid),channels=[0]).p_signal[:,0]
    x = resample_poly(x,FS,rate)
    mixed,mask = challenge(x,"train",seq)
    with np.load(DATA/f"{db}-{rid}.npz") as z:
        require(np.array_equal(z["label"][1],mask),"Wrong assignment")
        s = np.vstack([spectral_signal(v,180) for v in (x,mixed)])
        require(np.array_equal(s[:,:5],z["spec"].reshape(-1,5)),"Waveform mismatch")
        h = frozen(z["ch"].reshape(-1,5,900),s[:,:5])[1]
        return h,s,z["label"].ravel()


def fit(x,y):
    import torch
    from torch import nn
    mean,scale = x.mean(0),np.maximum(x.std(0),.001)
    v = torch.from_numpy(np.clip((x-mean)/scale,-8,8))
    target = torch.from_numpy(y)
    nets,reference = [],[]
    for seed in SEEDS:
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(v.shape[1],48),nn.SiLU(),nn.Linear(48,24),nn.SiLU(),nn.Linear(24,4))
        opt = torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.002)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,24,eta_min=.0004)
        for _ in range(24):
            for idx in torch.randperm(len(x)).split(256):
                opt.zero_grad(set_to_none=True)
                nn.functional.cross_entropy(net(v[idx]),target[idx]).backward()
                opt.step()
            sched.step()
        nets.append([[layer.weight.tolist(),layer.bias.tolist()] for layer in net if isinstance(layer,nn.Linear)])
        reference.append(net(v[:128]).softmax(1).detach().numpy())
    head = dict(mean=mean.tolist(),scale=scale.tolist(),nets=nets)
    np.testing.assert_allclose(classify(x[:128],head),np.mean(reference,axis=0),atol=2e-6)
    return head


if __name__=="__main__":
    import torch
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    RUN.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(5) as pool:
        rows = list(pool.map(pair,enumerate(split(training_ids())[0])))
    h,s,y = map(np.concatenate,zip(*rows))
    print("Counts",np.bincount(y),flush=True)
    models = dict(train=sha(ROOT/"isolated_train.py"),encoder=sha(ROOT/"isolated_model.py"))
    for mode in HEADS:
        models[mode] = fit(design(mode,h,s),y)
        print(mode,flush=True)
    save_json(PUB/"isolated.json",models)
