"""Independent checks on path selection, gradient isolation and deployment."""
import unittest

import numpy as np
import torch

from teacher import finish as f, relay as r


class TestClosing(unittest.TestCase):
    def test_selection(self):
        idx = []
        for key in (1,2,3):
            for i,m in enumerate(r.LABELS):
                rank = 6001
                if key<3 and i in (1,3,5):
                    rank = 3000-(key==1 and i==5)
                idx.append(dict(skill="race",key=key,method=m,rank=rank,first=10*len(idx),length=10))
        ids,_,choices = f.schedule(idx,updates=3)
        self.assertEqual([v["winner"] for v in choices],[r.LABELS[5],"late","early"])
        self.assertEqual([v["fallback"] for v in choices],[0,0,1])
        for j in range(2):
            np.testing.assert_array_equal(ids[:,5+j],ids[:,f.FULL.index(f.MAP[f.ROUTED[j]])])
        a,b,c = np.random.default_rng(f.SEED).random((3,3,f.SIZE))
        for i in range(len(a)):
            for j in range(f.SIZE):
                k = int(a[i,j]*3)
                baseline = k*len(r.LABELS)
                picks = [int(b[i,j]*len(r.LABELS)),
                         (1,3,5)[int(b[i,j]*3)] if k<2 else 0,(5,1,0)[k],
                         r.LABELS.index("half"),r.LABELS.index("early-688")]
                for h,which in enumerate(picks):
                    self.assertEqual(ids[i,h,j],10*(baseline+which)+int(c[i,j]*10))

    def test_batch_vs_independent(self):
        rng = torch.Generator().manual_seed(123)
        x = torch.randn(7*f.SIZE,419,generator=rng)
        x[:,413:] = (x[:,413:]*8).clamp(-1,1)
        x[:,17] = torch.rand(len(x),generator=rng)
        idx = torch.randint(len(x),(3,7,f.SIZE),generator=rng)
        idx[0,6] = int(torch.argmax(x[:,17]))
        result,history = f.advance(x,idx,f.initial(),"cpu")
        self.assertEqual(float(history[0,1,6]),0.)
        for j,m in enumerate(f.METHODS):
            params = [p.clone() for p in f.initial()]
            if m in f.ROUTED:
                params += [p.clone() for p in params[4:]]
                train = params[6:]
            else:
                train = params
            for p in train:
                p.requires_grad_(True)
            opt = torch.optim.Adam(train,lr=f.COST[m],eps=1e-5)
            for i,ids in enumerate(idx):
                raw = x[ids[j]]
                v = raw[:,:413]
                y = raw[:,413:]
                h = torch.tanh(v@params[0].T+params[1])
                h = torch.tanh(h@params[2].T+params[3])
                pred = h@params[4].T+params[5]
                if m in f.ROUTED:
                    pred = torch.where(v[:,17:18]<=f.LIMIT,h@params[6].T+params[7],pred)
                error = torch.where(y==1.,torch.relu(1.-pred),pred-y)
                loss = torch.where(y==-1.,torch.relu(pred+1.),error).square().mean()
                opt.zero_grad()
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(train,1.)
                opt.step()
                np.testing.assert_allclose([float(loss.detach()),float(norm)],history[i,:,j],rtol=2e-5,atol=2e-6)
            for a,b in zip(result[j],params,strict=True):
                torch.testing.assert_close(a,b,rtol=1e-5,atol=3e-7)

    def test_cut(self):
        state = f.initial()+[torch.zeros(6,64),torch.arange(6,dtype=torch.float32)-3]
        x = np.zeros(413,np.float32)
        for step in (0,687,688,749,750,1499):
            x[17] = max(.5,1.-step/1500.)
            u = f.act(state,x)
            expected = r.decision("early",x) if step<688 else np.array([-1,-1,-1,0,1,1])
            np.testing.assert_array_equal(u,expected)


if __name__=="__main__":
    unittest.main()
