"""Paired ablations for the error-count and noise-source tasks (CPU)."""
import argparse
import json
import time

from multi_data import RUN, split, training_ids, np, save_json
from multi_model import SEEDS, ARMS
from wave_train import ErrorNet, export, metric, EPOCHS, torch, nn
from confirm import sha

F = nn.functional


class ContextNet(ErrorNet):
    def __init__(self):
        super().__init__()
        self.fusion = nn.Linear(29,16)
        self.offset = nn.Linear(16,2)
        self.noise = nn.Linear(16,4)

    def forward(self, x, spec):
        h = self.blocks(x)
        pooled = torch.cat((h.mean(dim=2),spec),dim=1)
        z = F.silu(self.fusion(pooled))
        counts = F.softplus(self.head(h)+self.offset(z).unsqueeze(-1))
        return counts.reshape(-1,2,10,15).sum(3), self.noise(z)


def load(ids):
    arrays = []
    for db,rid in ids:
        with np.load(RUN/f"{db}-{rid}.npz") as z:
            arrays.append(tuple(z[key] for key in ("ch","spec","y","label")))
    x,s,y,l = (torch.from_numpy(np.concatenate(v,axis=1)) for v in zip(*arrays))
    return x,s,y.float(),l


def serialize(net, arm, seed, epoch):
    data = dict(mode=arm,seed=seed,epoch=epoch,layers=export(net))
    for k in ("fusion","offset","noise"):
        m = getattr(net,k)
        data[k] = [m.weight.tolist(),m.bias.tolist()]
    path = RUN/f"{arm}-{seed}.json"
    path.write_bytes((json.dumps(data,separators=(",",":"),allow_nan=False)+"\n").encode())


@torch.no_grad()
def evaluate(net, val, ids, bands):
    net.eval()
    x,s,y,_ = val
    results = []
    for i in range(2):
        pred = []
        for batch,spec in zip(x[i].split(128),s[i].split(128),strict=True):
            rates,_ = net(batch,spec if bands else torch.zeros_like(spec))
            pred.append(rates)
        scores = torch.cat(pred).sum((1,2)).numpy()
        results.append(metric(ids,scores,y[i].sum((1,2)).numpy()))
    return results,float(np.mean([list(row.values()) for row in results]))


def train(arm, seed, data, val, ids):
    torch.manual_seed(seed)
    net = ContextNet()
    opt = torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.00035)
    x,s,y,l = data
    w = torch.tensor([1.,15.,15.,15.])
    bands = arm in ("bands","joint")
    best,history = -1,[]
    for epoch in range(1,EPOCHS+1):
        t = time.monotonic()
        net.train()
        for idx in torch.randperm(x.shape[1]).split(128):
            src = (idx//180+epoch)%2 if arm!="plain" else torch.zeros_like(idx)
            inp = x[src,idx]
            inp[:,0] *= torch.randint(2,(len(idx),1))*2-1
            spec = s[src,idx]
            opt.zero_grad(set_to_none=True)
            rate,logits = net(inp,spec if bands else torch.zeros_like(spec))
            loss = (rate-y[src,idx]*torch.log(rate+1e-7)).mean()
            if arm=="joint":
                loss = loss+.01*F.cross_entropy(logits,l[src,idx],weight=w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
        schedule.step()
        groups,score = evaluate(net,val,ids,bands)
        history.append(dict(epoch=epoch,natural=groups[0],mixed=groups[1],mean=score))
        if score>best:
            best = score
            serialize(net,arm,seed,epoch)
            with torch.no_grad():
                vx,vs = val[0][1,:32],val[1][1,:32]
                a,b = net(vx,vs if bands else torch.zeros_like(vs))
                np.savez(RUN/f"torch-{arm}-{seed}.npz",rate=a.numpy(),prob=b.softmax(1).numpy())
        print(seed,arm,epoch,round(score,4),round(time.monotonic()-t,1),flush=True)
    return history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("seed",type=int,choices=SEEDS)
    seed = parser.parse_args().seed
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    train_ids,val_ids = split(training_ids())
    data,val = load(train_ids),load(val_ids)
    out = dict(seed=seed,torch=torch.__version__,inputs=sha(RUN/"inputs.json"),
               parameters=sum(p.numel() for p in ContextNet().parameters()))
    for arm in ARMS:
        out[arm] = train(arm,seed,data,val,val_ids)
        save_json(RUN/f"history-{seed}.json",out)


if __name__=="__main__":
    main()
