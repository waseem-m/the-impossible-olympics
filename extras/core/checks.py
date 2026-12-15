"""Developer calibration and unit checks, no parameter search or production seeds."""
import unittest, json, sys
from pathlib import Path
import numpy as np
import mujoco as mj
import torch as th
from arena import Race,HalfCheetahEnv,DEFAULT,H,schedule,script
from train import build,nets,action

def same(a,b,tol=1e-8):
    np.testing.assert_allclose(a,b,rtol=0,atol=tol)

class Checks(unittest.TestCase):
    def test_nominal(self):
        e=Race()
        ref=HalfCheetahEnv()
        ref.model.opt.disableflags|=int(mj.mjtDisableBit.mjDSBL_WARMSTART)
        ref.reset(seed=42)
        e.reset(seed=42,options=dict(tape=script()))
        total=0
        for i,u in enumerate(np.random.default_rng(1).uniform(-1,1,(H,6))):
            _,r,end,trunc,_=e.step(u)
            ref.step(u)
            same(e.data.qpos,ref.data.qpos)
            same(e.data.qvel,ref.data.qvel)
            total+=r
            assert end==(i==255) and not trunc
        same(total,e.last[2])
        assert e.model.na==0 and e.dt==.05
        e.close();ref.close()

    def test_physics(self):
        e=Race(); f=Race()
        f.reset(seed=3,options=dict(tape=script()))
        for w in (1,2,3,0):
            e.reset(seed=3,options=dict(tape=script(w,w)))
            same(e.obs()[17:20],(np.eye(4)[w,1:]*(np.array(DEFAULT)-1)),1e-7)
            e.data.qpos[1]=4
            e.data.qvel[:]=0
            e.data.qpos[2:]=0
            e.step(np.zeros(6))
            same(e.data.qvel[1],-.05*9.81*(.4 if w==1 else 1))
            e.reset(seed=3,options=dict(tape=script(w,w)))
            e.step(np.ones(6))
            same(e.data.ctrl,[.35 if w==3 else 1]*3+[1]*3)
            assert (e.data.actuator_force[:3]==e.data.ctrl[:3]).all()
            contacts=[]
            for _ in range(80):
                e.step(np.zeros(6))
                contacts.extend(c.friction[0] for c in e.data.contact)
            assert contacts
            same(contacts,.1 if w==2 else .4)
            same(f.model.geom_friction[:,0],.4)
        e.reset(seed=3,options=dict(tape=script(0,3)))
        f.reset(seed=3,options=dict(tape=script(0,3)))
        e.data.qpos[0]+=20
        for i in range(170):
            same(f.obs(),e.obs(),1e-6)
            assert e.w==(3 if 64<=i<160 else 0)
            for env in (e,f): env.step(np.zeros(6))
        same(e.data.qpos[0]-f.data.qpos[0],20)
        e.close();f.close()

    def test_schedule(self):
        counts=np.zeros((4,4),int)
        for j in range(1000):
            a=schedule('Atlas',222,j)
            w=schedule('Jolt',222,j)
            same(a[0],w[0])
            assert np.all(a==a[0]) and np.all(np.sort(w,axis=1)==[0,0,0,1,2,3])
            counts+=np.bincount((w[:-1]*4+w[1:]).ravel(),minlength=16).reshape(4,4)
        p=2/255
        target=np.eye(4)*(1-p)
        target[0,1:]=p/3;target[1:,0]=p
        freq=counts/counts.sum(1)[:,None]
        print('transition counts',counts)
        assert np.all(abs(freq-target)<=6*np.sqrt(target*(1-target)/counts.sum(1)[:,None]))

    def test_gauges(self):
        m=build('Blitz',101)
        p=m.policy
        o=th.ones(4,21);o[:,17:20]=0
        for offset in (0,-.5):
            p.zero_grad()
            o[:,17:20]=offset
            z,v,lp=p(o,deterministic=True)
            if offset==0: base=z.clone(),v.clone()
            else:
                assert th.equal(base[0],z) and th.equal(base[1],v)
            (z.sum()+v.sum()).backward()
            for net in nets(p):
                assert bool(net[0].weight.grad[:,17:20].abs().sum())==(offset!=0)
        m.env.close()

def audit(name):
    d=Path('runs')/name
    cfg=json.loads((d/'config.json').read_text())
    m=build(cfg['camp'],cfg['seed'],cfg['k'],cfg['cost'],cfg['gamma'],cfg['strength'])
    assert all(cfg[k]==v for k,v in m.config.items())
    b=np.load(d/'sample.npz')
    e=m.env.envs[0]
    o,_=e.reset()
    assert np.any(abs(b['z'])>1)
    for t,z in enumerate(b['z']):
        same(b['obs'][t],o)
        assert e.w==b['w'][t]
        o,r,*_=e.step(z.clip(-1,1))
        same(r,b['r'][t],1e-6)
    x=th.tensor(b['obs'])
    z=th.tensor(b['z'])
    with th.no_grad():
        v,lp,_=m.policy.evaluate_actions(x,z)
        same(v.flatten(),b['v'],1e-6)
        mu=m.policy.get_distribution(x).distribution.mean
        manual=-.5*(((z-mu)/np.exp(-.5))**2-1+np.log(2*np.pi)).sum(1)
        same(manual,b['lp'],4e-6)
        a=0.;err=[]
        for t in reversed(range(H)):
            a=float(b['r'][t])+cfg['gamma']*((float(v[t+1]) if t<255 else 0)+.95*a)-float(v[t])
            err.append(abs(a-b['adv'][t]))
        assert max(err)<1e-4
        p=m.policy
        p.load_state_dict(th.load(d/'1.pt',weights_only=True))
        _,new,_=p.evaluate_actions(x,z)
        ratio=th.exp(new-lp)
        adv=th.tensor(b['adv'])
        same(th.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv),th.where(adv>=0,ratio.clamp(max=1.2),ratio.clamp(min=.8))*adv)
        print(name,'max GAE residual',max(err),'first z',z[0].tolist(),'lp',lp[0].item(),'ratio',ratio[0].item())
    m.env.close()
if __name__=='__main__':
    for name in sys.argv[1:]:audit(name)
    unittest.main(argv=sys.argv[:1],verbosity=2)
