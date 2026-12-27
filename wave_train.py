"""Train the dual-head convolutional models without opening any EDB file."""
import time
import json
from pathlib import Path
from wave_data import RUN, split, training_ids, cache_path, np
from study import fit, inclusion
from confirm import save_json
import torch
from torch import nn

SEED = 20261228
CONFIG = [(16,11,3,1), (24,7,2,1), (24,5,1,2), (24,5,1,3)]
EPOCHS = 10


class ErrorNet(nn.Module):
    def __init__(self):
        super().__init__()
        blocks = []
        c = 5
        for out,k,s,d in CONFIG:
            blocks.append(nn.Sequential(nn.Conv1d(c,out,k,stride=s,padding=d*(k//2),dilation=d,bias=False),
                                        nn.BatchNorm1d(out), nn.SiLU()))
            c = out
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Conv1d(c,2,1)
        nn.init.constant_(self.head.bias, -6.4)

    def forward(self,x):
        local = nn.functional.softplus(self.head(self.blocks(x)))
        return local.reshape(-1,2,10,15).sum(3)


def export(net):
    layers = []
    for conv,bn,_ in net.blocks:
        scale = bn.weight / (bn.running_var + bn.eps).sqrt()
        layers.append(dict(w=(conv.weight * scale[:,None,None]).tolist(),
                           b=(bn.bias-bn.running_mean*scale).tolist(),
                           stride=conv.stride[0], dilation=conv.dilation[0]))
    layers.append(dict(w=net.head.weight.tolist(), b=net.head.bias.tolist(),stride=1,dilation=1))
    return layers


def load(pairs):
    arrays=[]
    for pair in pairs:
        with np.load(cache_path(*pair)) as z:
            arrays.append((z["channels"],z["features"],z["targets"]))
    x, f, y = (np.concatenate(v) for v in zip(*arrays))
    return torch.from_numpy(x), f, torch.from_numpy(y).float()


def metric(pairs, scores, truth):
    out = {}
    for i,(db,rid) in enumerate(pairs):
        total = out.setdefault(db,[0.,0.])
        e = truth[i*180:(i+1)*180]
        total[0] += float(inclusion(scores[i*180:(i+1)*180],18) @ e)
        total[1] += float(e.sum())
    return {k:float(a/b) for k,(a,b) in out.items()}


def train(name, train_data, val_data, val_ids):
    torch.manual_seed(SEED)
    x, _, y = train_data
    vx, _, vy = val_data
    net = ErrorNet()
    opt = torch.optim.AdamW(net.parameters(), lr=.003,weight_decay=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.00035)
    best,history = -1, []
    for epoch in range(1,EPOCHS+1):
        t = time.monotonic()
        net.train()
        for idx in torch.randperm(len(x)).split(128):
            inp = x[idx]
            signs = torch.randint(2,(len(idx),1))*2-1
            inp[:,0] *= signs
            if name == "markers":
                inp[:,0] = 0
            opt.zero_grad(set_to_none=True)
            rate = net(inp)
            loss = (rate-y[idx]*torch.log(rate+1e-7)).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
        schedule.step()
        net.eval()
        with torch.no_grad():
            out = []
            for batch in vx.split(128):
                inp = batch.clone()
                if name == "markers":
                    inp[:,0] = 0
                out.append(net(inp))
            pred = torch.cat(out).numpy()
            m = metric(val_ids,pred.sum((1,2)),vy.numpy().sum((1,2)))
            quality = float(np.mean(list(m.values())))
            history.append(dict(epoch=epoch,coverage=m,mean=quality))
            if quality > best:
                best = quality
                save_json(RUN/(name+".json"),dict(mode=name,epoch=epoch,layers=export(net)))
                np.save(RUN/(name+"-val.npy"),pred)
            print(name,epoch,round(quality,5),round(time.monotonic()-t,1),flush=True)
    return history


def main():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    train_ids, val_ids = split(training_ids())
    a,b = load(train_ids),load(val_ids)
    baseline = fit(a[1],a[2].numpy().sum((1,2)))
    save_json(RUN/"pooled.json",baseline)
    run = dict(seed=SEED,torch=torch.__version__,train=train_ids,validation=val_ids,
               parameters=sum(p.numel() for p in ErrorNet().parameters()))
    for name in ("wave","markers"):
        run[name] = train(name,a,b,val_ids)
        save_json(RUN/"training.json",run)


if __name__ == "__main__":
    main()
