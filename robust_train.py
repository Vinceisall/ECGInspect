"""Five matched arms. Never read held-out signals or annotations."""
import argparse
import json
import time
from multi_train import ContextNet, load, split, training_ids, F, torch, export, evaluate
from robust_data import RUN, ARMS, SEEDS, np, ROOT, sha, save_json, require
from robust_grad import pair_loss, update, summary
from robust_probe import probe

EPOCHS = 8


class PairedNet(ContextNet):
    def hidden(self,x,s):
        h = self.blocks(x)
        z = F.silu(self.fusion(torch.cat((h.mean(2),s),1)))
        r = F.softplus(self.head(h)+self.offset(z).unsqueeze(-1))
        return r.reshape(-1,2,10,15).sum(3), self.noise(z), h


def batch_ids(n,epoch,seed):
    # Every two epochs use each location once with its counterpart.
    rng = np.random.default_rng(seed*100+epoch//2)
    return np.array_split(rng.permutation(n),2)[epoch%2]


def train(arm,seed,data,val,ids):
    torch.manual_seed(seed)
    net = PairedNet()
    opt = torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.00035)
    w = torch.tensor([1.,15.,15.,15.])
    epochs = []
    for epoch in range(EPOCHS):
        net.train()
        stats = []
        t = time.monotonic()
        losses = []
        for idx in torch.from_numpy(batch_ids(data[0].shape[1],epoch,seed)).split(64):
            x,s,y,l = (a[:,idx].flatten(0,1) for a in data)
            x[:,0] *= (torch.randint(2,(len(idx),1))*2-1).repeat(2,1)
            opt.zero_grad(set_to_none=True)
            rate,logits,h = net.hidden(x,s)
            count = (rate-y*torch.log(rate+1e-7)).mean()
            aux = .01*F.cross_entropy(logits,l,weight=w)
            stable,rank = pair_loss(h,rate,y,l)
            main = count+.003*stable+.003*rank if arm in ("pair","both") else count
            losses.append(torch.stack((count,stable,rank,aux)).detach())
            if arm=="single":
                main.backward()
            else:
                stats.append(update(net,main,aux,arm in ("project","both")))
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
        schedule.step()
        groups,score = evaluate(net,val,ids,True)
        epochs.append(dict(epoch=epoch+1,loss=torch.stack(losses).mean(0).tolist(),
                           layers=summary(stats) if stats else None,
                           validation=groups,mean=score))
        print(seed,arm,epoch+1,round(score,4),round(time.monotonic()-t,1),flush=True)
    base = f"{arm}-{seed}"
    with torch.no_grad():
        x,s = val[0][1,:64],val[1][1,:64]
        rates,prob = net(x,s)
        np.savez(RUN/f"torch-{base}.npz",rate=rates.numpy(),prob=prob.softmax(1).numpy())
        model = dict(mode=arm,seed=seed,epoch=EPOCHS,layers=export(net))
        for k in ("fusion","offset","noise"):
            layer = getattr(net,k)
            model[k] = [layer.weight.tolist(),layer.bias.tolist()]
        (RUN/(base+".json")).write_bytes((json.dumps(model,separators=(",",":"),allow_nan=False)+"\n").encode())
    return dict(epochs=epochs,probe=probe(net,val) if arm!="single" else None)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed",type=int,choices=SEEDS)
    parser.add_argument("arms",nargs="+",choices=ARMS)
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    tr,va = split(training_ids())
    RUN.mkdir(exist_ok=True,parents=True)
    data,val = load(tr),load(va)
    require(data[0].shape[:2]==(2,19980),"Changed training cohort")
    for arm in args.arms:
        out = train(arm,args.seed,data,val,va)
        save_json(RUN/f"log-{arm}-{args.seed}.json",dict(seed=args.seed,arm=arm,torch=torch.__version__,
                  source=sha(ROOT/"robust_train.py"),**out))
