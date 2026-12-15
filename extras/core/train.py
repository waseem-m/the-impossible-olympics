"""Stage 1/2 development PPO only. A round is one full rollout and its optimization."""
import time, json, csv, hashlib, sys
from pathlib import Path
import numpy as np
import torch as th
from torch import nn
import stable_baselines3 as sb
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.distributions import DiagGaussianDistribution
from arena import Race, starts, H, DEFAULT, script
th.set_num_threads(1)

def nets(p):
    return (p.mlp_extractor.policy_net,p.mlp_extractor.value_net)

def verify(m,gamma):
    p=m.policy
    expected=dict(n_envs=6,n_steps=256,batch_size=128,n_epochs=10,gae_lambda=.95,
                  normalize_advantage=False,gamma=gamma,ent_coef=0.,vf_coef=.5,
                  max_grad_norm=.5,clip_range_vf=None,use_sde=False,target_kl=None)
    config={k:getattr(m,k) for k in expected}
    assert expected==config and m.device.type=='cpu' and not p.squash_output
    assert all(m.clip_range(t)==.2 and m.lr_schedule(t)==.0003 for t in (0,.5,1))
    assert isinstance(p.action_dist,DiagGaussianDistribution)
    assert tuple(p.log_std.shape)==(6,) and (p.log_std==-.5).all() and p.log_std.requires_grad
    assert isinstance(p.optimizer,th.optim.Adam)
    group=p.optimizer.param_groups[0]
    assert (group['lr'],group['eps'],group['weight_decay'],group['betas'])==(.0003,1e-5,0,(.9,.999))
    for net in nets(p):
        assert list(map(type,net))==[nn.Linear,nn.Tanh,nn.Linear,nn.Tanh]
        assert [tuple(net[i].weight.shape) for i in (0,2)]==[(64,21),(64,64)]
        assert net[0].weight.requires_grad and not net[0].weight[:,17:20].any()
    assert nets(p)[0][0] is not nets(p)[1][0]
    assert p.action_net.out_features==6 and p.value_net.out_features==1
    assert m.get_vec_normalize_env() is None
    assert (m.rollout_buffer.gamma,m.rollout_buffer.gae_lambda)==(gamma,.95)
    return dict(**config,sb3=sb.__version__,torch=th.__version__,device=str(m.device),
                policy=str(p),optimizer=str(p.optimizer),log_std=p.log_std.tolist(),
                distribution=type(p.action_dist).__name__,squash=p.squash_output,
                clip=m.clip_range(1.),lr=m.lr_schedule(1.),vecnormalize=False,
                init=hashlib.sha256(b''.join(v.numpy().tobytes() for v in p.state_dict().values())).hexdigest())

def build(camp,seed,k=1.,cost=0.,gamma=1.,strength=DEFAULT):
    vec=DummyVecEnv([lambda i=i: Race(camp,seed,i,strength,k,cost) for i in range(6)])
    m=Pilot('MlpPolicy',vec,n_steps=H,batch_size=128,n_epochs=10,gamma=gamma,
        normalize_advantage=False,seed=seed,device='cpu',learning_rate=.0003,
        policy_kwargs=dict(net_arch=dict(pi=[64,64],vf=[64,64]),activation_fn=nn.Tanh,
                           log_std_init=-.5,optimizer_kwargs=dict(eps=1e-5)))
    with th.no_grad():
        for net in nets(m.policy):
            net[0].weight[:,17:20].zero_()
    m.config=verify(m,gamma)
    return m

@th.no_grad()
def action(p,o):
    return p.action_net(p.mlp_extractor.policy_net(th.from_numpy(o)[None]))[0].clamp(-1,1).numpy()

def earth(p):
    e=Race()
    results=[]
    for seed,_,_ in starts():
        o,_=e.reset(seed=seed,options=dict(tape=script()))
        inv=0
        for _ in range(H):
            o,*_=e.step(action(p,o))
            inv+=np.cos(e.data.qpos[2])<0
        results.append([float(e.last[2]),float(inv/H)])
    e.close()
    return results

class Pilot(sb.PPO):
    def save_dev(self,i):
        th.save(self.policy.state_dict(),self.path/f'{i}.pt')
        r=earth(self.policy)
        (self.path/f'{i}.json').write_text(json.dumps(r))
        print(i,'earth median, inverted:',np.median(r,0),'above 10m:',sum(x>10 for x,_ in r),flush=True)

    def train(self):
        i=self.num_timesteps//1536
        envs=self.env.envs
        worlds=np.stack([e.last[0] for e in envs])
        target=[6,0,0,0] if envs[0].camp=='Blitz' else [3,1,1,1]
        assert all(np.all((worlds==j).sum(0)==n) for j,n in enumerate(target))
        self.poses.update(np.stack([e.last[1] for e in envs]).tobytes())
        self.worlds.update(worlds[:,0].tobytes())
        buf=self.rollout_buffer
        sat=(np.abs(buf.actions)>1).mean((0,1))
        ret=buf.rewards.sum(0).mean()
        assert np.isfinite(buf.returns).all() and np.all(buf.episode_starts[0]) and not buf.episode_starts[1:].any()
        if i==1:
            np.savez_compressed(self.path/'sample.npz',obs=buf.observations[:,0],z=buf.actions[:,0],
                lp=buf.log_probs[:,0],v=buf.values[:,0],r=buf.rewards[:,0],adv=buf.advantages[:,0],w=worlds[0])
        t=time.monotonic()
        super().train()
        dt=time.monotonic()-t
        stats=self.logger.name_to_value
        gauges=[float(net[0].weight[:,17:20].detach().norm()) for net in nets(self.policy)]
        if envs[0].camp=='Blitz': assert gauges==[0.,0.]
        assert self._n_updates==10*i and self.policy.optimizer.param_groups[0]['lr']==.0003
        vals=[stats['train/'+x] for x in ['value_loss','policy_gradient_loss','clip_fraction','std']]
        assert np.isfinite(vals).all()
        now=time.monotonic()
        self.out.writerow([i,self.num_timesteps,now-self.begin,now-self.previous,dt,ret,
            np.mean([e.last[2] for e in envs]),*vals,*gauges,*sat,*[int((worlds==j).sum()) for j in range(4)],
            np.count_nonzero(np.diff(worlds,axis=1))])
        if i in (1,16,32,51,64,128,256,384,512): self.save_dev(i)
        self.previous=time.monotonic()

def run(label,camp,seed,k=1.,cost=0.,gamma=1.,*levels):
    assert seed in (101,102) and camp in ('Blitz','Atlas','Jolt')
    path=Path('runs')/label
    path.mkdir()
    m=build(camp,seed,k,cost,gamma,levels or DEFAULT)
    m.path=path
    cfg=dict(**m.config,k=k,cost=cost,strength=levels or DEFAULT,seed=seed,camp=camp)
    (path/'config.json').write_text(json.dumps(cfg,indent=2))
    m.poses,m.worlds=hashlib.sha256(),hashlib.sha256()
    m.save_dev(0)
    np.random.seed(seed+1000)
    th.manual_seed(seed+2000)
    with (path/'metrics.csv').open('w',buffering=1) as f:
        m.out=csv.writer(f)
        m.out.writerow('round steps elapsed seconds optimize return metres vloss ploss clip std actor critic s0 s1 s2 s3 s4 s5 E M B S swaps'.split())
        m.begin=m.previous=time.monotonic()
        m.learn(512*1536,log_interval=None)
        (path/'done.json').write_text(json.dumps(dict(seconds=time.monotonic()-m.begin,poses=m.poses.hexdigest(),worlds=m.worlds.hexdigest())))
    m.env.close()
if __name__=='__main__':
    run(sys.argv[1],sys.argv[2],int(sys.argv[3]),*map(float,sys.argv[4:]))
