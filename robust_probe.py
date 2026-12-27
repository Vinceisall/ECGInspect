"""Replay the previous two joint models on internal validation without changing weights."""
from multi_train import load, split, training_ids, ContextNet, F, torch
from multi_model import PUB as PREV, SEEDS as OLD
from robust_data import read, RUN, np, save_json
from robust_grad import update, summary


def probe(net,val):
    net.eval()
    x,s,y,label = (a[1] for a in val)
    report = {}
    rng = np.random.default_rng(731)
    for j,name in enumerate(("none","bw","ma","em")):
        idx = rng.permutation(np.flatnonzero(label.numpy()==j))[:270]
        stats = []
        for batch in np.array_split(idx,9):
            rate,logit = net(x[batch],s[batch])
            loss = (rate-y[batch]*torch.log(rate+1e-7)).mean()
            stats.append(update(net,loss,.01*F.cross_entropy(logit,label[batch]),False))
        report[name] = summary(stats)
    return report


def restore(seed):
    d = read(PREV/f"joint-{seed}.json")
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


if __name__=="__main__":
    torch.set_num_threads(3)
    val = load(split(training_ids())[1])
    reports = {s:probe(restore(s),val) for s in OLD}
    RUN.mkdir(exist_ok=True,parents=True)
    save_json(RUN/"prior.json",reports)
    for n in ("none","bw","ma","em"):
        print(n,[sum(reports[s][n][i]["negative"] for s in OLD) for i in range(5)])
