"""Learn one public warning decision. Each source, initialization and loss has its own parameters."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic, process_time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from response import games as g
from response.pilot import NAMES, read, write
from practice import sha

torch.set_num_threads(1)
TYPES = ("soft","best","clock","expected","values","bandit")
SEEDS = tuple(range(57030,57038))
ORDER = [(name,mode,seed) for name in NAMES for mode in TYPES for seed in SEEDS]
STEPS = 128
OUTPUT = g.PUBLIC/"selectors"
DEVICE = "cuda"


def checksum(a):
    return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def initialize(seed):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(18,32),nn.Tanh(),nn.Linear(32,32),nn.Tanh(),nn.Linear(32,6))
    return [p.detach() for p in model.parameters()]


def pack(spec,device):
    states = {s:initialize(s) for _,_,s in spec}
    return [nn.Parameter(torch.stack([states[s][i] for _,_,s in spec]).to(device))
            for i in range(6)]


def normalized(x,valid):
    assert x.shape==(*valid.shape,18) and valid.any(1).all()
    avg = np.stack([rows[mask].mean(axis=0,dtype=np.float64) for rows,mask in zip(x,valid,strict=True)])
    sd = np.stack([rows[mask].std(axis=0,dtype=np.float64) for rows,mask in zip(x,valid,strict=True)])
    sd = np.maximum(sd,.01)
    return avg,sd


def features(x,mode,source,avg,scale):
    i = NAMES.index(source)
    z = ((x-avg[i])/scale[i]).astype(np.float32)
    if mode=="clock":
        z[..., :17] = 0.
    return z


def one_label(n):
    return np.random.default_rng(57022).integers(0,6,n)


def school(x,data,order,device):
    valid = data["lag"][:,:,0]>=0
    d = data["metres"]
    assert d.shape==(*valid.shape,6)
    choice = one_label(x.shape[1])
    mean,sd = normalized(x,valid)
    features_,values_,mask_,methods = [],[],[],[]
    for source,mode,_ in order:
        i = NAMES.index(source)
        features_.append(features(x[i],mode,source,mean,sd))
        if mode=="bandit":
            # Keep unobserved outcomes out of the training tensor entirely.
            observed = np.zeros_like(d[i])
            rows = np.arange(len(choice))
            observed[rows,choice] = d[i,rows,choice]
            values_.append(observed)
        else:
            values_.append(d[i])
        mask_.append(valid[i])
        methods.append(TYPES.index(mode))
    x = torch.as_tensor(np.stack(features_),device=device)
    y = torch.as_tensor(np.stack(values_),device=device,dtype=torch.float32)
    mask = torch.as_tensor(np.stack(mask_),device=device,dtype=torch.float32)
    methods = torch.as_tensor(methods,device=device)
    choice = torch.as_tensor(choice,device=device)[None,:,None].expand(len(order),-1,-1)
    w = y/8
    centred = w-w.mean(-1,keepdim=True)
    soft = centred.softmax(-1)
    # Use the simulation's original float64 values to break ties in the winner label.
    hard = F.one_hot(torch.as_tensor(np.stack(values_).argmax(-1),device=device),6).float()
    targets = torch.where((methods==1)[:,None,None],hard,soft)
    return x,(targets,centred,w-5,choice,methods,mask),mean,sd


def predict(weights,x):
    for j in (0,2,4):
        x = torch.bmm(x,weights[j].transpose(1,2))+weights[j+1][:,None]
        if j!=4:
            x = x.tanh()
    return x


def loss(out,labels):
    probs,relative,values,choice,methods,mask = labels
    terms = -(out.log_softmax(-1)*probs).sum(-1)
    exact = -(out.softmax(-1)*relative).sum(-1)
    error = (out-values).square()
    single = error.gather(-1,choice).squeeze(-1)
    terms = torch.where(methods[:,None]==3,exact,terms)
    terms = torch.where(methods[:,None]==4,error.mean(-1),terms)
    terms = torch.where(methods[:,None]==5,single,terms)
    return (terms*mask).sum(1)/mask.sum(1)


def update(weights,opt,obs,targets):
    opt.zero_grad(set_to_none=True)
    value = loss(predict(weights,obs),targets)
    value.sum().backward()
    norm = sum(q.grad.square().flatten(1).sum(1) for q in weights).sqrt()
    scaling = (.5/(norm+1e-6)).clamp(max=1.)
    for w in weights:
        w.grad.mul_(scaling.view(-1,*([1]*(w.ndim-1))))
    opt.step()
    return value.detach(),norm


def policy(arrays,source,mode,seed):
    """Return the CPU actor used by the live simulator. Reads only the public vector."""
    ix = ORDER.index((source,mode,seed))
    theta = [torch.from_numpy(arrays[f"p{j}"][ix]) for j in range(6)]

    @torch.no_grad()
    def deploy(x):
        assert x.shape==(18,) and x.dtype==np.float32 and np.isfinite(x).all()
        z = torch.from_numpy(features(x,mode,source,arrays["mean"],arrays["sd"]))
        for j in (0,2,4):
            z = F.linear(z,theta[j],theta[j+1])
            if j<4:
                z = z.tanh()
        return g.e.LAGS[int(torch.argmax(z))]
    return deploy


def scores(arrays,x):
    """Recompute deterministic choices in one batch. Cross-check warning decisions separately."""
    z = np.stack([features(x,mode,source,arrays["mean"],arrays["sd"]) for source,mode,_ in ORDER])
    weights = [torch.from_numpy(arrays[f"p{j}"]) for j in range(6)]
    with torch.no_grad():
        return predict(weights,torch.from_numpy(z)).numpy()


def decisions(arrays,x):
    logits = scores(arrays,x)
    result = logits.argmax(-1)
    # A near tie can depend on matrix multiplication order. The single-vector CPU actor rules.
    sorted_ = np.sort(logits,axis=-1)
    for i,j in np.argwhere(sorted_[:,:,-1]-sorted_[:,:,-2]<1e-4):
        result[i,j] = g.e.LAGS.index(policy(arrays,*ORDER[i])(x[j]))
    return result


def sources():
    return dict(samples=sha(g.PUBLIC/"school/receipt.json"),engine=sha(Path(g.__file__)),
                student=sha(Path(__file__)),protocol=sha(g.RULE))


def train(dest,device):
    x,data = g.inspect("school")
    dest.mkdir(parents=True,exist_ok=False)
    if device=="cuda":
        torch.cuda.init()
        torch.set_float32_matmul_precision("highest")
    begin,cpu = monotonic(),process_time()
    inputs,targets,mean,sd = school(x,data,ORDER,device)
    weights = pack(ORDER,device)
    opt = torch.optim.Adam(weights,lr=.003,eps=1.e-5,foreach=False)
    saved = []
    for _ in range(STEPS):
        saved.append(torch.stack(update(weights,opt,inputs,targets),dim=-1))
    trajectory = torch.stack(saved).cpu().numpy()
    assert np.isfinite(trajectory).all()
    elapsed,cost = monotonic()-begin,process_time()-cpu
    arrays = {f"p{i}":w.detach().cpu().numpy() for i,w in enumerate(weights)}
    arrays.update(mean=mean,sd=sd)
    with (dest/"weights.npz").open("xb") as f:
        np.savez_compressed(f,**arrays)
    curves = []
    for i,(name,mode,seed) in enumerate(ORDER):
        for j in range(0,STEPS,16):
            block = trajectory[j:j+16,i]
            curves.append(dict(source=name,method=mode,seed=seed,end=j+16,
                               loss=float(block[:,0].mean()),norm=float(block[:,1].mean())))
    write(dest/"curves.csv",curves)
    doc = dict(sources=sources(),order=ORDER,steps=STEPS,device=device,torch=str(torch.__version__),
               model=torch.cuda.get_device_name() if device=="cuda" else "cpu",seconds=elapsed,cpu=cost,
               count=len(ORDER),params=sum(q[0].numel() for q in weights),
               single=checksum(one_label(x.shape[1])),valid=(data["lag"][:,:,0]>=0).sum(axis=1).tolist(),
               files={p.name:sha(p) for p in sorted(dest.iterdir())})
    with (dest/"receipt.json").open("x") as f:
        json.dump(doc,f,indent=2)
        f.write("\n")
    print(len(ORDER),"learned selectors",round(elapsed,2),"s",doc["model"])


def restore(dest=OUTPUT):
    x,data = g.inspect("school")
    doc = json.loads((dest/"receipt.json").read_text())
    assert doc["sources"]==sources() and doc["count"]==len(ORDER)
    assert doc["order"]==[list(v) for v in ORDER] and doc["steps"]==STEPS
    assert doc["params"]==1862 and doc["single"]==checksum(one_label(x.shape[1]))
    assert all(sha(dest/name)==v for name,v in doc["files"].items())
    with np.load(dest/"weights.npz",allow_pickle=False) as z:
        arrays = dict(z)
    assert len(arrays)==8 and all(np.isfinite(w).all() for w in arrays.values())
    for j,layer in enumerate(initialize(SEEDS[0])):
        assert arrays[f"p{j}"].shape==(len(ORDER),*layer.shape)
    valid = data["lag"][:,:,0]>=0
    assert doc["valid"]==valid.sum(axis=1).tolist()
    for key,a in zip(("mean","sd"),normalized(x,valid),strict=True):
        np.testing.assert_array_equal(a,arrays[key])
    rows = read(dest/"curves.csv")
    assert [(r["source"],r["method"],int(r["seed"]),int(r["end"])) for r in rows]==[
        (*v,t) for v in ORDER for t in range(16,STEPS+1,16)]
    for k in ("norm","loss"):
        assert all(np.isfinite(float(r[k])) for r in rows)
    return arrays


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("--train",type=Path)
    parser.add_argument("--device",choices=("cpu","cuda"),default=DEVICE)
    args = parser.parse_args()
    if args.train:
        train(args.train,args.device)
    params = restore(args.train or OUTPUT)
    print("Verified",len(params["p0"]),"policies")
