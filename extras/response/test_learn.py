"""Only synthetic outcomes here. The pilot is never used to fit parameters."""
import unittest
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from response import learn as m, games as g


def toy(n=29):
    gen = np.random.default_rng(12)
    x = gen.normal(size=(2,n,18)).astype(np.float32)
    d = gen.uniform(15.,75.,size=(2,n,6))
    x[0,0] = 0.
    x[1,-1] = 0.
    lag = np.zeros_like(d)
    lag[0,0] = lag[1,-1] = -1
    return x,dict(metres=d,lag=lag)


def compare(dev):
    obs,data = toy()
    cases = [(name,mode,m.SEEDS[0]) for name in m.NAMES for mode in m.TYPES]
    if dev=="cuda":
        torch.set_float32_matmul_precision("highest")
    x,y,mean,sd = m.school(obs,data,cases,dev)
    params = m.pack(cases,dev)
    opt = torch.optim.Adam(params,lr=.003,eps=1e-5,foreach=False)
    for _ in range(3):
        m.update(params,opt,x,y)
    # Separate model, raw labels, independent clip and optimizer, in float32 on CPU.
    deviations = []
    for j,(source,kind,seed) in enumerate(cases):
        i = m.NAMES.index(source)
        torch.manual_seed(seed)
        actor = nn.Sequential(nn.Linear(18,32),nn.Tanh(),nn.Linear(32,32),nn.Tanh(),nn.Linear(32,6))
        optimizer = torch.optim.Adam(actor.parameters(),lr=.003,eps=1e-5,foreach=False)
        selected = data["lag"][i,:,0]>=0
        z = obs[i,selected].astype(float)
        z = ((z-z.mean(0))/np.maximum(.01,z.std(0))).astype(np.float32)
        if kind=="clock":
            z[:,:17] = 0.
        np.testing.assert_allclose(z,x[j].cpu().numpy()[selected],rtol=1e-6)
        r = torch.tensor(data["metres"][i,selected],dtype=torch.float32)
        indices = np.random.default_rng(57022).integers(0,6,len(obs[i]))[selected]
        for _ in range(3):
            out = actor(torch.from_numpy(z))
            if kind in ("soft","clock"):
                loss = F.cross_entropy(out,(r/8).softmax(-1))
            elif kind=="best":
                loss = F.cross_entropy(out,r.argmax(-1))
            elif kind=="expected":
                loss = -((r-r.mean(1,keepdim=True))*out.softmax(1)).sum(1).mean()/8.
            elif kind=="values":
                loss = F.mse_loss(out,(r-40)/8)
            else:
                a = torch.arange(len(z))
                loss = F.mse_loss(out[a,indices],(r[a,indices]-40)/8)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(),.5)
            optimizer.step()
        for w,p in zip(params,actor.parameters(),strict=True):
            deviations.append(float((w[j].detach().cpu()-p.detach()).abs().max()))
    return max(deviations)


class Defence(unittest.TestCase):
    def test_separation(self):
        a,b = [g.design(k)[0] for k in g.SPLITS]
        self.assertEqual((len(a),len(b)),(400,480))
        self.assertFalse(set(j[1] for j in a)&set(j[1] for j in b))
        self.assertTrue(all(j[1]!=7101 for j in a+b))
        self.assertEqual(len({j[2] for j in a+b}|set(g.p.PILOT)),928)
        self.assertFalse(set(g.e.LAGS)-set(range(251)))
        self.assertEqual(len(m.ORDER),96)

    def test_actions(self):
        obs,data = toy()
        x,y,mean,sd = m.school(obs,data,m.ORDER,"cpu")
        params = m.pack(m.ORDER,"cpu")
        arrays = {f"p{i}":p.detach().numpy() for i,p in enumerate(params)}
        arrays.update(mean=mean,sd=sd)
        labels = m.decisions(arrays,obs[1])
        for i,key in enumerate(m.ORDER):
            fn = m.policy(arrays,*key)
            ref = [g.e.LAGS.index(fn(row)) for row in obs[1]]
            np.testing.assert_array_equal(ref,labels[i])
            if key[1]=="clock":
                r = obs[1,0].copy()
                r[:17] += 50.
                self.assertEqual(fn(r),fn(obs[1,0]))
            if key[1]=="soft":
                idx = [j for j,h in enumerate(m.ORDER) if h[2]==key[2]]
                for p in params:
                    torch.testing.assert_close(p[i].expand_as(p[idx]),p[idx],atol=0,rtol=0)
        self.assertTrue(torch.isfinite(m.loss(m.predict(params,x),y)).all())

    def test_unseen_label(self):
        x,d = toy()
        one = [(m.NAMES[0],"bandit",57030)]
        a,y,*_ = m.school(x,d,one,"cpu")
        ws = m.pack(one,"cpu")
        loss = m.loss(m.predict(ws,a),y)
        keep = m.one_label(x.shape[1])[:,None]==np.arange(6)
        d["metres"][0,~keep] = 200.
        b,z,*_ = m.school(x,d,one,"cpu")
        later = m.loss(m.predict(ws,b),z)
        torch.testing.assert_close(loss,later,atol=0,rtol=0)

    def test_against_single(self):
        delta = compare("cpu")
        self.assertLess(delta,1e-5)
        print("CPU max abs",delta)

    @unittest.skipUnless(torch.cuda.is_available(),"No visible NVIDIA device")
    def test_cuda(self):
        delta = compare("cuda")
        self.assertLess(delta,2e-5)
        print("CUDA max abs",delta)


if __name__=="__main__":
    unittest.main()
