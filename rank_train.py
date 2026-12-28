"""End-to-end record-list objectives. Each forward pass sees an entire half-hour."""
import argparse
import copy
import json
from multi_train import ContextNet, export, torch, F, nn, split, training_ids, load
from rank_input import ARMS, RUN, SEEDS, ROOT, sha, np, save_json

K = 18
WARM = 3
EPOCHS = 8
TAU = .35
WEIGHT = .01


def inclusion(scores,k=K,tau=TAU):
    """Entropic relaxation of the k-hot mask, with the implicit threshold derivative."""
    if not 0 < k < scores.shape[-1] or tau<=0 or not torch.isfinite(scores).all():
        raise ValueError("Invalid list, budget or temperature")
    with torch.no_grad():
        low = scores.amin(-1,keepdim=True)-40*tau
        high = scores.amax(-1,keepdim=True)+40*tau
        for _ in range(42):
            mid = (low+high)*.5
            over = ((scores-mid)/tau).sigmoid().sum(-1,keepdim=True)>k
            low,high = torch.where(over,mid,low),torch.where(over,high,mid)
        threshold = (low+high)*.5
        p = ((scores-threshold)/tau).sigmoid()
        d = p*(1-p)
        w = d/d.sum(-1,keepdim=True).clamp_min(1e-24)
    # The threshold's derivative with respect to score j is w_j.
    shift = ((scores-scores.detach())*w).sum(-1,keepdim=True)
    return ((scores-threshold-shift)/tau).sigmoid()


def objective(rate,target,arm):
    count = (rate-target*torch.log(rate+1e-7)).mean()
    if arm=="count":
        return count
    y = target.sum((1,2))
    score = torch.log(rate.sum((1,2))+1e-5)
    if arm=="pair":
        gain = (y[:,None]-y[None,:]).clamp_min(0)
        pair = (gain*F.softplus(score[None,:]-score[:,None])).sum()/gain.sum().clamp_min(1)
        return count+WEIGHT*pair
    if arm not in ("soft","pure"):
        raise ValueError(arm)
    oracle = y.topk(K).values.sum()
    regret = (oracle-inclusion(score)@y)/oracle.clamp_min(1)
    return regret if arm=="pure" else count+WEIGHT*regret


def save(net,arm,seed,val):
    name = f"{arm}-{seed}"
    d = dict(mode=arm,seed=seed,epoch=EPOCHS,layers=export(net))
    for k in ("fusion","offset","noise"):
        layer = getattr(net,k)
        d[k] = [layer.weight.tolist(),layer.bias.tolist()]
    (RUN/(name+".json")).write_bytes((json.dumps(d,separators=(",",":"),allow_nan=False)+"\n").encode())
    with torch.no_grad():
        np.save(RUN/(name+".npy"),net(val[0][0,:180],val[1][0,:180])[0].numpy())


@torch.no_grad()
def validate(net,val):
    net.eval()
    x,s,y,_ = val
    total,hit,best = 0,0,0
    for i in range(0,x.shape[1],180):
        a,b = x[0,i:i+180],s[0,i:i+180]
        alt = a.clone()
        alt[:,0] *= -1
        score = (net(a,b)[0]+net(alt,b)[0]).sum((1,2))
        truth = y[0,i:i+180].sum((1,2))
        total += int(truth.sum())
        hit += int(truth[torch.argsort(score,descending=True,stable=True)[:K]].sum())
        best += int(truth.topk(K).values.sum())
    return dict(errors=total,hit=hit,oracle=best)


def epochs(net,arm,seed,train,val,start,stop):
    lr = .003 if start==0 else .00065
    opt = torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,stop-start,eta_min=lr*.2)
    history = []
    x,s,y,_ = train
    for epoch in range(start,stop):
        gen = torch.Generator().manual_seed(100*seed+epoch)
        net.train()
        for i in torch.randperm(x.shape[1]//180,generator=gen).tolist():
            version = (i+epoch)%2
            sl = slice(i*180,(i+1)*180)
            a = x[version,sl].clone()
            a[:,0] *= torch.randint(2,(180,1),generator=gen)*2-1
            opt.zero_grad(set_to_none=True)
            rate,_ = net(a,s[version,sl])
            loss = objective(rate,y[version,sl],arm)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        sched.step()
        report = validate(net,val)
        history.append(dict(epoch=epoch+1,**report))
        print(seed,arm,epoch+1,report["hit"],flush=True)
    return history


def main(seed):
    RUN.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    tr,va = split(training_ids())
    train,val = load(tr),load(va)
    net = ContextNet()
    history = dict(seed=seed,torch=torch.__version__,source=sha(ROOT/"rank_train.py"))
    history["warm"] = epochs(net,"count",seed,train,val,0,WARM)
    for arm in ARMS:
        branch = copy.deepcopy(net)
        history[arm] = epochs(branch,arm,seed,train,val,WARM,EPOCHS)
        save(branch,arm,seed,val)
    save_json(RUN/f"history-{seed}.json",history)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed",type=int,choices=SEEDS)
    main(parser.parse_args().seed)
