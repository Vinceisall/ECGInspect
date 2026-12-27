"""Layerwise primary-first projection, diagnostics and matched pair loss."""
import torch
from torch.nn import functional as F


def pair_loss(h,rate,y,label):
    """Align stable pairs only. Rank directional changes in total error counts."""
    a,b = y.chunk(2)
    injected = label.chunk(2)[1]>0
    same = injected & (a==b).all(dim=(1,2))
    ha,hb = h.reshape(len(h),24,10,15).mean(3).chunk(2)
    cost = (1-F.cosine_similarity(ha,hb,dim=1)).mean(1)
    stable = (same*cost).sum()/same.sum().clamp_min(1)
    sign = (b-a).sum((1,2)).sign()
    changed = injected & (sign!=0)
    left,right = (rate.sum((1,2))+.05).log().chunk(2)
    ranking = (changed*F.softplus(-sign*(right-left))).sum()/changed.sum().clamp_min(1)
    return stable,ranking


def project(g,a,active=True):
    """Remove only the opposing component of the auxiliary gradient."""
    dot = g@a
    gg,aa = g@g,a@a
    scale = torch.sqrt(gg*aa).clamp_min(1e-24)
    adjusted = a-dot.clamp_max(0)/gg.clamp_min(1e-24)*g if active else a
    # Both dots use the original norm product to avoid unstable cosines near zero.
    stats = torch.stack((dot/scale,(g@adjusted)/scale,gg.sqrt(),aa.sqrt(),
                         (a-adjusted).square().sum(),aa))
    return adjusted,stats


def shared(net):
    return [tuple(layer.parameters()) for layer in (*net.blocks,net.fusion)]


def update(net,primary,aux,active):
    """Compute both backwards before writing any parameter gradients."""
    groups = shared(net)
    main = tuple(p for layer in groups for p in layer)+tuple(net.head.parameters())+tuple(net.offset.parameters())
    secondary = tuple(p for layer in groups for p in layer)+tuple(net.noise.parameters())
    gm = torch.autograd.grad(primary,main,retain_graph=True)
    ga = torch.autograd.grad(aux,secondary)
    start,stats = 0,[]
    for layer in groups:
        end = start+len(layer)
        g,a = [torch.cat([v.flatten() for v in task[start:end]]) for task in (gm,ga)]
        corrected,summary = project(g,a,active)
        stats.append(summary)
        for p,new in zip(layer,(g+corrected).split([p.numel() for p in layer]),strict=True):
            p.grad = new.view_as(p)
        start = end
    for params,grads in ((main,gm),(secondary,ga)):
        for p,z in zip(params[start:],grads[start:],strict=True):
            p.grad = z
    return torch.stack(stats)


def summary(stats):
    x = torch.stack(stats)
    return [dict(n=len(x),negative=int((v[:,0]<-1e-6).sum()),
                 residual=int((v[:,1]<-1e-6).sum()),cosine=float(v[:,0].mean()),
                 norm_ratio=float(v[:,3].sum()/v[:,2].sum().clamp_min(1e-20)),
                 removed=float(v[:,4].sum()/v[:,5].sum().clamp_min(1e-20)))
            for v in x.unbind(1)]
