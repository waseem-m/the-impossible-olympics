"""A batch of independent stopping policies. Only deployment-time readings enter logits."""
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(1)
N = 20
GRID = np.arange(125,1126,50)
SCHOOL = range(371000,371768)
PRACTICE = range(372000,372256)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass
class Races:
    keys: np.ndarray
    costs: np.ndarray
    active: np.ndarray
    features: np.ndarray

    def tensors(self,modes,device):
        keep = torch.tensor([m=="state" for m in modes],device=device)
        assert all(m in ("state","clock") for m in modes)
        body = torch.tensor(self.features,dtype=torch.float32,device=device)[None]
        observed = body*keep[:,None,None,None]
        clock = torch.eye(N,device=device).expand(len(modes),len(self.keys),-1,-1)
        alive = torch.as_tensor(self.active,device=device)
        x = torch.cat((clock,observed),-1)*alive[None,:,:,None]
        dist = torch.as_tensor(self.costs,dtype=torch.float32,device=device)
        return x.flatten(1,2),alive,dist


def read(file,keys,take=None):
    with np.load(file,allow_pickle=False) as z:
        assert np.array_equal(z["times"],GRID) and np.array_equal(z["keys"],keys)
        a = z["result"][:take]
        x = z["sensors"][:take,:N]
        assert np.array_equal(a[:,:,4],a[:,:,6]-a[:,:,5])
        assert np.array_equal(a[:,:,8],a[:,:,2]>GRID)
        assert np.array_equal(a[:,:,3],np.clip(a[:,:,2]-GRID-250,0,875))
        alive = a[:,:N,8].astype(bool)
        assert not (alive[:,1:] & ~alive[:,:-1]).any()
        assert np.isfinite(a).all() and np.isfinite(x).all() and x.shape==(len(a),N,7)
        assert np.array_equal(a[:,:N,0][~alive],np.broadcast_to(a[:,N:,0],alive.shape)[~alive])
        return Races(z["keys"][:take],a[:,:,0],alive,x)


def initial(seed):
    gen = torch.Generator().manual_seed(seed)
    out = []
    for i,j in ((27,32),(32,32),(32,2)):
        w = torch.nn.init.orthogonal_(torch.empty(j,i),.01 if j==2 else math.sqrt(2),gen)
        b = torch.zeros(j)
        if j==2:
            b[1] = -2.75
        out.extend((w,b))
    return out


def bundle(seeds,device):
    states = {s:initial(s) for s in seeds}
    return [torch.stack(vals).to(device).requires_grad_() for vals in zip(*(states[s] for s in seeds))]


def logits(weights,x):
    for k in (0,2,4):
        x = torch.bmm(x,weights[k].transpose(-1,-2))+weights[k+1][:,None,:]
        if k<4:
            x = x.tanh()
    return (x[:,:,1]-x[:,:,0]).view(len(x),-1,N)


def law(logit,alive):
    """Mass of each first announcement plus the untouched remainder at the deadline."""
    p = logit.sigmoid()*alive
    survival = torch.cat((torch.ones_like(p[:,:,:1]),(1-p).cumprod(-1)),-1)
    return torch.cat((p*survival[:,:,:-1],survival[:,:,-1:]),-1)


def wait_cost(logit,alive,dist):
    p = logit.sigmoid()*alive
    v = dist[None,:,N].expand(len(logit),-1)
    out = []
    for j in reversed(range(N)):
        out.append(v)
        v = torch.lerp(v,dist[:,j],p[:,:,j])
    return torch.stack(out[::-1],-1)


@torch.no_grad()
def advice(logit,alive,dist,temp):
    q = wait_cost(logit,alive,dist)
    return (logit+(q-dist[None,:,:N])/temp[:,None,None]).sigmoid()


def hindsight(alive,dist):
    reachable = torch.cat((alive,torch.ones_like(alive[:,:1])),-1)
    index = dist.masked_fill(~reachable,torch.inf).argmin(-1)
    cuts = torch.arange(N,device=dist.device)
    return (cuts==index[:,None]).float(),alive & (cuts<=index[:,None])


def select(logit,alive):
    bits = (logit>0) & alive
    return torch.cat((bits,torch.ones_like(bits[:,:,:1])),-1).to(torch.int32).argmax(-1)


def clip(weights):
    """Independent norm per replica. A single failing actor cannot scale its neighbours."""
    norm2 = sum(p.grad.flatten(1).square().sum(1) for p in weights)
    factor = (.5/(norm2.sqrt()+1e-6)).clamp(max=1.)
    for p in weights:
        p.grad.mul_(factor.view(-1,*([1]*(p.ndim-1))))
    return norm2.sqrt()


def fit(train, recipes, steps, lr, device, refresh=8):
    seeds,modes,methods,temps = zip(*recipes)
    x,alive,dist = train.tensors(modes,device)
    w = bundle(seeds,device)
    adam = torch.optim.Adam(w,lr=lr,eps=1e-5)
    temp = torch.tensor(temps,device=device,dtype=x.dtype)
    hard = torch.tensor([m=="hard" for m in methods],device=device)
    exact = torch.tensor([m=="exact" for m in methods],device=device)
    labels, before = hindsight(alive,dist)
    mask = torch.where(hard[:,None,None],before,alive)
    count = mask.sum((1,2)).clamp_min(1)
    log = []
    for step in range(steps):
        l = logits(w,x)
        if step%refresh==0:
            teacher = advice(l,alive,dist,temp)
            target = torch.where(hard[:,None,None],labels,teacher)
        cost = (law(l,alive)*dist).sum(-1).mean(-1)
        loss = F.binary_cross_entropy_with_logits(l,target,reduction="none")
        obj = torch.where(exact,cost/20.,(loss*mask).sum((1,2))/count)
        adam.zero_grad(set_to_none=True)
        obj.sum().backward()
        norm = clip(w)
        adam.step()
        log.append(torch.stack((cost.detach(),obj.detach(),norm)))
    history = torch.stack(log).cpu().numpy()
    assert np.isfinite(history).all()
    return [p.detach().cpu() for p in w],history


@torch.no_grad()
def assess(weights, recipes, races):
    x,alive,_ = races.tensors([r[1] for r in recipes],"cpu")
    l = logits(weights,x)
    assert torch.isfinite(l).all()
    choice = select(l,alive).numpy()
    distribution = law(l.double(),alive).numpy()
    assert np.allclose(distribution.sum(-1),1.)
    d = races.costs
    shuffled = d.mean(0)[choice].mean(1)
    scores = d[np.arange(len(d)),choice].mean(1)
    mean = (distribution*d).sum(-1).mean(1)
    return choice,scores,shuffled,mean


def hardware(device):
    torch.set_float32_matmul_precision("highest")
    if device=="cuda":
        assert torch.cuda.is_available()
        torch.cuda.set_per_process_memory_fraction(.32)
        return torch.cuda.get_device_name()
    return "CPU"
