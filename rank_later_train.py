"""Fine-tune fused count checkpoints with matched ranking and counting updates."""
import argparse
import copy
import json
from multi_train import ContextNet, torch, nn, split, training_ids, load
from rank_train import validate, objective
from rank_later_input import RUN, SEEDS, ROOT, sha, np, save_json, read, require

EPOCHS = 4


def restore(seed):
    d = read(ROOT/f"robust/single-{seed}.json")
    net = ContextNet()
    # Probe the fused convolution weights and biases, not training-time BN coordinates.
    with torch.no_grad():
        for block,row in zip(net.blocks,d["layers"][:-1],strict=True):
            conv = block[0]
            conv.weight.copy_(torch.tensor(row["w"]))
            conv.bias = torch.nn.Parameter(torch.tensor(row["b"]))
            block[1] = torch.nn.Identity()
        for layer,k in ((net.fusion,"fusion"),(net.offset,"offset"),(net.noise,"noise"),(net.head,"head")):
            w,b = d[k] if k!="head" else (d["layers"][-1]["w"],d["layers"][-1]["b"])
            layer.weight.copy_(torch.tensor(w))
            layer.bias.copy_(torch.tensor(b))
    return net.eval()


def export(net):
    return [dict(w=c.weight.tolist(),b=c.bias.tolist(),stride=c.stride[0],dilation=c.dilation[0])
            for c in [b[0] for b in net.blocks]+[net.head]]


def save(net,arm,seed,val):
    name = f"{arm}-{seed}"
    d = dict(mode=arm,seed=seed,epoch=EPOCHS,layers=export(net))
    for k in ("fusion","offset","noise"):
        layer = getattr(net,k)
        d[k] = [layer.weight.tolist(),layer.bias.tolist()]
    (RUN/(name+".json")).write_bytes((json.dumps(d,separators=(",",":"),allow_nan=False)+"\n").encode())
    with torch.no_grad():
        np.save(RUN/(name+".npy"),net(val[0][0,:180],val[1][0,:180])[0].numpy())


def epochs(net,arm,seed,train,val,start,stop):
    lr = .0001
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
    require(not (RUN/"prediction-lock.json").exists(),"Already sealed")
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    tr,va = split(training_ids())
    train,val = load(tr),load(va)
    net = restore(seed)
    history = dict(seed=seed,torch=torch.__version__,source=sha(ROOT/"rank_later_train.py"),
                   start=sha(ROOT/f"robust/single-{seed}.json"),baseline=validate(net,val))
    for arm in ("count","pure"):
        branch = copy.deepcopy(net)
        history["ft"+arm] = epochs(branch,arm,seed,train,val,0,EPOCHS)
        save(branch,"ft"+arm,seed,val)
    save_json(RUN/f"history-{seed}.json",history)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed",type=int,choices=SEEDS)
    main(parser.parse_args().seed)
