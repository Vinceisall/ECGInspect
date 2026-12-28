"""Accumulate whole-list gradients before clipping to retain relative event costs."""
import argparse
import copy
import json
import numpy as np
from rank_later_train import restore, export, load, split, training_ids, torch, nn, validate
from rank_train import objective, K
from cost_model import ROOT, RUN, SEEDS, TRAIN, THRESHOLD
from confirm import require, sha, save_json
from transfer_study import read

EPOCHS = 6
BATCH = 8


def costs(y,arm):
    """Compute fixed weights from both views of the training partition only."""
    counts = y.sum((2,3)).reshape(2,-1,180)
    h = counts.topk(K).values.sum(-1)
    if arm in ("count","equal"):
        w = torch.ones_like(h)
    elif arm=="sqrt":
        w = h.sqrt()
    elif arm=="linear":
        w = h
    else:
        raise ValueError(arm)
    return w/w.mean().clamp_min(1e-8)


def train(net,arm,seed,data,val):
    x,s,y,_ = data
    w = costs(y,arm)
    opt = torch.optim.AdamW(net.parameters(),lr=.00025,weight_decay=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.00005)
    history = []
    for epoch in range(EPOCHS):
        net.train()
        gen = torch.Generator().manual_seed(seed*100+epoch)
        norms = []
        for indices in torch.randperm(w.shape[1],generator=gen).split(BATCH):
            opt.zero_grad(set_to_none=True)
            for i in indices.tolist():
                ver = (i+epoch)%2
                sl = slice(180*i,180*(i+1))
                a = x[ver,sl].clone()
                a[:,0] *= torch.randint(2,(180,1),generator=gen)*2-1
                rate,_ = net(a,s[ver,sl])
                loss = objective(rate,y[ver,sl],"count" if arm=="count" else "pure")
                (loss*w[ver,i]/len(indices)).backward()
            norm = nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            norms.append(float(norm))
            opt.step()
        schedule.step()
        record = dict(epoch=epoch+1,updates=len(norms),clipped=sum(j>1 for j in norms),
                      **validate(net,val))
        history.append(record)
        print(seed,arm,epoch+1,record["hit"],record["clipped"],flush=True)
    return history


def save(net,arm,seed,val):
    d = dict(mode=arm,seed=seed,epoch=EPOCHS,layers=export(net))
    for k in ("fusion","offset","noise"):
        layer = getattr(net,k)
        d[k] = [layer.weight.tolist(),layer.bias.tolist()]
    name = f"{arm}-{seed}"
    (RUN/(name+".json")).write_bytes((json.dumps(d,separators=(",",":"),allow_nan=False)+"\n").encode())
    with torch.no_grad():
        np.save(RUN/(name+".npy"),net(val[0][0,:180],val[1][0,:180])[0].numpy())


def main(seed):
    RUN.mkdir(exist_ok=True,parents=True)
    require(not (RUN/"prediction-lock.json").exists(),"Already sealed")
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    tr,va = split(training_ids())
    require((len(tr),len(va))==(111,27),"Unexpected split")
    hashes = read(ROOT/"robust/training.json")["inputs"]
    require(all(sha(ROOT/f"runtime/multi/{n}.npz")==h for n,h in hashes.items()),"Training data changed")
    data,val = load(tr),load(va)
    events = data[2].sum((2,3)).reshape(2,-1,180).sum(-1)
    require(float(events[0].quantile(.75))==THRESHOLD,"Density threshold changed")
    net = restore(seed)
    log = dict(seed=seed,torch=torch.__version__,source=sha(ROOT/"cost_train.py"),
               plan=sha(ROOT/"cost/plan.md"),start=sha(ROOT/f"robust/single-{seed}.json"),
               baseline=validate(net,val),weights={})
    for arm in TRAIN:
        w = costs(data[2],arm)
        log["weights"][arm] = dict(peak=float(w.max()),dense_mass=float(w[events>=THRESHOLD].sum()/w.sum()))
        branch = copy.deepcopy(net)
        log[arm] = train(branch,arm,seed,data,val)
        save(branch,arm,seed,val)
    save_json(RUN/f"history-{seed}.json",log)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed",type=int,choices=SEEDS)
    main(parser.parse_args().seed)
