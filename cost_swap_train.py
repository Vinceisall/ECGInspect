"""Correct cross-boundary errors with a count anchor. Only development labels are used."""
import argparse
import copy
import torch
from torch.nn.functional import softplus
from cost_train import (RUN, ROOT, SEEDS, EPOCHS, BATCH, restore, load, split, training_ids, nn,
                        save, validate, objective, K, require, sha, save_json, read)
from cost_model import PUB


def exchanges(score,y,k=K):
    if score.ndim!=1 or y.shape!=score.shape or not 0<k<len(y):
        raise ValueError("Bad score list")
    current = torch.argsort(score.detach(),descending=True,stable=True)
    desired = current[torch.argsort(y[current],descending=True,stable=True)[:k]]
    present = torch.zeros_like(score,dtype=torch.bool)
    present[current[:k]] = True
    target = torch.zeros_like(present)
    target[desired] = True
    incoming = desired[~present[desired]]
    outgoing = current[:k][~target[current[:k]]]
    outgoing = outgoing[torch.argsort(y[outgoing],stable=True)]
    return incoming,outgoing


def penalty(rate,y,mode,scale):
    score = torch.log(rate.sum((1,2))+1e-5)
    a,b = exchanges(score,y)
    loss = softplus(score[b]-score[a])
    if mode=="uniform":
        return loss.sum()/max(1,len(a))
    if mode=="swap":
        return loss@(y[a]-y[b])/scale
    raise ValueError(mode)


def train(net,mode,seed,data,val,scale):
    x,s,y,_ = data
    opt = torch.optim.AdamW(net.parameters(),lr=.00025,weight_decay=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.00005)
    history = []
    for epoch in range(EPOCHS):
        net.train()
        gen = torch.Generator().manual_seed(seed*100+epoch)
        norms = []
        for indices in torch.randperm(x.shape[1]//180,generator=gen).split(BATCH):
            opt.zero_grad(set_to_none=True)
            for i in indices.tolist():
                ver = (i+epoch)%2
                sl = slice(180*i,180*(i+1))
                a = x[ver,sl].clone()
                a[:,0] *= torch.randint(2,(180,1),generator=gen)*2-1
                rate,_ = net(a,s[ver,sl])
                truth = y[ver,sl]
                loss = objective(rate,truth,"count")+.1*penalty(rate,truth.sum((1,2)),mode,scale)
                (loss/len(indices)).backward()
            norms.append(float(nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)))
            opt.step()
        schedule.step()
        history.append(dict(epoch=epoch+1,clipped=sum(n>1 for n in norms),**validate(net,val)))
        print(seed,mode,epoch+1,history[-1]["hit"],flush=True)
    return history


def main(seed):
    RUN.mkdir(exist_ok=True,parents=True)
    require(not (RUN/"swap-lock.json").exists(),"Already sealed")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    tr,va = split(training_ids())
    hashes = read(ROOT/"robust/training.json")["inputs"]
    require(all(sha(ROOT/f"runtime/multi/{n}.npz")==h for n,h in hashes.items()),"Training data changed")
    data,val = load(tr),load(va)
    scale = data[2].sum((2,3)).reshape(-1,180).topk(K).values.sum(-1).mean()
    net = restore(seed)
    log = dict(seed=seed,torch=torch.__version__,scale=float(scale),source=sha(ROOT/"cost_swap_train.py"),
               plan=sha(PUB/"swap.md"),start=sha(ROOT/f"robust/single-{seed}.json"))
    for arm in ("uniform","swap"):
        branch = copy.deepcopy(net)
        log[arm] = train(branch,arm,seed,data,val,scale)
        save(branch,arm,seed,val)
    save_json(RUN/f"swap-history-{seed}.json",log)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed",type=int,choices=SEEDS)
    main(parser.parse_args().seed)
