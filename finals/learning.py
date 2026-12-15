"""Fresh on-policy trajectories for four course algorithms on one simulator.

SB3 supplies the sampler for all four methods. Only PPO uses its optimizer loop.
"""
import csv
import hashlib
import json
import time
from pathlib import Path

import gymnasium
import mujoco
import numpy as np
import stable_baselines3 as sb
import torch as th
from torch import nn
from stable_baselines3.common.distributions import DiagGaussianDistribution
from stable_baselines3.common.vec_env import DummyVecEnv

from arena import DEFAULT, H, Race, schedule
from train import nets
from protocol import MILESTONES, METHODS, digest, check, LOCK

SIZE = H*6
th.set_num_threads(1)


def advantages(method, reward, value):
    """Time on axis 0, detached pre-update predictions, no terminal bootstrap."""
    with th.no_grad():
        if method == "TD":
            target = reward + th.cat([value[1:], th.zeros_like(value[:1])])
        else:
            assert method in ("MC", "Baseline")
            target = th.flip(th.cumsum(th.flip(reward, (0,)), 0), (0,))
        if method == "MC":
            return target, None
        return target-value, target


def full_losses(policy, obs, raw, signal, target):
    v, lp, _ = policy.evaluate_actions(obs, raw)
    actor = -(lp * signal.flatten().detach()).mean()
    mse = ((v.flatten()-target.flatten().detach())**2).mean() if target is not None else None
    return actor, mse, lp


def chain(old, arr):
    return hashlib.sha256(bytes.fromhex(old) + np.ascontiguousarray(arr).tobytes()).hexdigest()


def weights(policy):
    return hashlib.sha256(b''.join(v.numpy().tobytes() for v in policy.state_dict().values())).hexdigest()


def inspect(m, rate, width, passes=10, lam=.95):
    """Reject silent drift in library defaults and settings."""
    p = m.policy
    expected = dict(n_envs=6, n_steps=256, batch_size=128 if width else SIZE,
                    n_epochs=passes if width else 1, gamma=1., gae_lambda=lam,
                    ent_coef=0., vf_coef=.5, normalize_advantage=False, max_grad_norm=.5,
                    clip_range_vf=None, use_sde=False, target_kl=None)
    assert all(getattr(m, k)==v for k,v in expected.items())
    assert all(m.lr_schedule(t)==rate and m.clip_range(t)==(width or .2) for t in (0,.5,1))
    assert m.device.type=="cpu" and not p.squash_output and isinstance(p.action_dist, DiagGaussianDistribution)
    assert p.log_std.requires_grad and p.log_std.shape==(6,) and (p.log_std==-.5).all()
    assert isinstance(p.optimizer, th.optim.Adam)
    group=p.optimizer.param_groups[0]
    assert (group["lr"],group["eps"],group["weight_decay"],group["betas"])==(rate,1e-5,0,(.9,.999))
    for net in nets(p):
        assert list(map(type,net))==[nn.Linear,nn.Tanh,nn.Linear,nn.Tanh]
        assert [tuple(net[i].weight.shape) for i in (0,2)]==[(64,21),(64,64)]
        assert net[0].weight.requires_grad and not net[0].weight[:,17:20].any()
    assert nets(p)[0][0] is not nets(p)[1][0]
    assert p.action_net.out_features==6 and p.value_net.out_features==1
    assert m.get_vec_normalize_env() is None
    assert (m.rollout_buffer.gamma,m.rollout_buffer.gae_lambda)==(1.,lam)
    return dict(**expected, method=m.method, used_gae=bool(width), used_value=m.method!="MC",
                rate=rate, width=width, policy=str(p), optimizer=str(p.optimizer),
                distribution=type(p.action_dist).__name__, init=weights(p), log_std=p.log_std.tolist(),
                sampled_shape=[256,6,6], sb3=sb.__version__, torch=th.__version__, device="cpu",
                gym=gymnasium.__version__, numpy=np.__version__, mujoco=mujoco.__version__,
                strength=DEFAULT, protocol=digest(LOCK))


class OnPolicy(sb.PPO):
    def single_update(self):
        p,b=self.policy,self.rollout_buffer
        p.set_training_mode(True)
        obs=th.from_numpy(b.observations.reshape(SIZE,-1))
        raw=th.from_numpy(b.actions.reshape(SIZE,-1))
        signal,target=advantages(self.method, th.from_numpy(b.rewards), th.from_numpy(b.values))
        actor,mse,lp=full_losses(p,obs,raw,signal,target)
        # Batch-size-dependent GEMM kernels can change the last digits.
        delta=(lp.detach()-th.from_numpy(b.log_probs.flatten())).abs().max().item()
        assert np.isfinite(delta)
        loss=actor if mse is None else actor+self.vf_coef*mse
        p.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(p.parameters(), self.max_grad_norm, error_if_nonfinite=True)
        p.optimizer.step()
        self._n_updates+=1
        self.max_lp_diff=max(self.max_lp_diff, delta)
        return [None if mse is None else mse.item(), actor.item(), None, p.log_std.detach().exp().mean().item()]

    def train(self):
        i=self.offset + self.num_timesteps//SIZE
        b,p=self.rollout_buffer,self.policy
        assert b.full and b.actions.shape==(H,6,6) and np.isfinite(b.returns).all()
        assert np.all(b.episode_starts[0]) and not b.episode_starts[1:].any()
        envs = self.env.envs
        worlds=np.stack([e.last[0] for e in envs])
        poses=np.stack([e.last[1] for e in envs])
        expected=schedule(self.camp,self.seed,i-1).T
        assert np.array_equal(expected, worlds) and all(e.epoch==i for e in envs)
        target=[6,0,0,0] if self.camp=="Blitz" else [3,1,1,1]
        assert all(np.all((worlds==j).sum(0)==n) for j,n in enumerate(target))
        np.testing.assert_allclose(b.observations[:,:,17:20],envs[0].levels[worlds.T]-1,atol=1e-6)
        ret=b.rewards.astype(float).sum(0)
        if hasattr(self,"credit_monitor"):
            # An explicitly separate, post-study objective. Log physical metres separately.
            self.credit_monitor(self,b,i)
            ret=np.array([e.last[2] for e in envs])
        else:
            np.testing.assert_allclose(ret,[e.last[2] for e in envs],atol=2e-5,rtol=2e-6)
        for k,arr in zip(self.audit,(poses,worlds[:,0],worlds)):
            self.audit[k]=chain(self.audit[k],arr)
        sat=(abs(b.actions)>1).mean((0,1))
        if i==1:
            np.savez_compressed(self.path/"sample.npz",obs=b.observations[:,0],z=b.actions[:,0],
                     lp=b.log_probs[:,0],v=b.values[:,0],r=b.rewards[:,0],adv=b.advantages[:,0],w=worlds[0])
        t=time.monotonic()
        if self.method=="PPO":
            super().train()
            stats=self.logger.name_to_value
            vals=[stats["train/"+k] for k in ("value_loss","policy_gradient_loss","clip_fraction","std")]
        else:
            vals=self.single_update()
        dt=time.monotonic()-t
        assert np.isfinite([x for x in vals if x is not None]).all()
        assert self._n_updates==self.n_epochs*i
        steps=i*self.n_epochs*(SIZE//self.batch_size)
        assert p.optimizer.state[p.log_std]["step"].item()==steps
        assert p.optimizer.param_groups[0]["lr"]==self.config["rate"]
        gauges=[net[0].weight[:,17:20].detach().norm().item() for net in nets(p)]
        if self.camp=="Blitz":
            assert gauges==[0.,0.]
        self.log.writerow([i,i*SIZE,steps,time.monotonic()-self.begin,time.process_time()-self.cpu,dt,
                           ret.mean(),*vals,*gauges,*sat,*(int((worlds==w).sum()) for w in range(4)),
                           np.count_nonzero(np.diff(worlds,axis=1))])
        if i in MILESTONES or i==self.until:
            assert all(th.isfinite(v).all() for v in p.state_dict().values())
            th.save(p.state_dict(),self.path/f"{i}.pt")


# Optional follow-up comparisons. Original jobs always use the None branch.
COMPONENTS = {None:(10,.95), "one_pass":(1,.95), "td":(10,0.), "returns":(10,1.), "wide":(10,.95)}


def build(camp,seed,method,rate,width,explore=None,component=None):
    if component is not None:
        assert explore is None and method=="PPO" and camp=="Jolt" and rate==.0003
        assert width==(.2 if component=="wide" else .1)
    passes,lam=COMPONENTS[component]
    assert method in METHODS and (method=="PPO")==bool(width)
    vec=DummyVecEnv([lambda i=i:Race(camp,seed,i) for i in range(6)])
    m=OnPolicy("MlpPolicy",vec,n_steps=H,batch_size=128 if width else SIZE,n_epochs=passes if width else 1,
               gae_lambda=lam,
               gamma=1.,normalize_advantage=False,seed=seed,device="cpu",learning_rate=rate,
               clip_range=width or .2, policy_kwargs=dict(net_arch=dict(pi=[64,64],vf=[64,64]),
                   activation_fn=nn.Tanh, log_std_init=-.5, optimizer_kwargs=dict(eps=1e-5)))
    m.method,m.camp=method,camp
    with th.no_grad():
        for net in nets(m.policy):
            net[0].weight[:,17:20].zero_()
    m.config=dict(inspect(m,rate,width,passes,lam),seed=seed,camp=camp)
    if component is not None:
        m.config["component"]=component
    # Supplemental exploration arms only. Initial mean and critic match the control.
    if explore is not None:
        assert method=="PPO" and explore in (-1.5,0.)
        with th.no_grad():
            m.policy.log_std.fill_(explore)
        assert (m.policy.log_std==explore).all() and m.policy.log_std.requires_grad
        m.config.update(init=weights(m.policy),log_std=m.policy.log_std.tolist(),explore=explore)
    return m


def restore_rng(m, source):
    old=th.load(source/"resume.pt",weights_only=True)
    assert json.loads((source/"config.json").read_text())==json.loads(json.dumps(m.config))
    m.offset=old["round"]
    m.policy.load_state_dict(th.load(source/f"{m.offset}.pt",weights_only=True))
    m.policy.optimizer.load_state_dict(old["optimizer"])
    # A complete rollout always ends at a terminal. Recreate the next reset by index.
    for e in m.env.envs:
        e.epoch=m.offset-1
    m.audit=old["audit"]
    m._n_updates=old["n_updates"]
    m.max_lp_diff=old["max_lp_diff"]
    th.set_rng_state(old["rng"])
    a,b,c,d,e=old["np"]
    np.random.set_state((a,b.numpy(),c,d,e))


def run(path, camp, seed, method, rate, width, until, resume=None, keep=False, explore=None, component=None, supplement=None):
    check()
    path=Path(path)
    path.mkdir(parents=True)
    m=build(camp,seed,method,rate,width,explore,component)
    m.path,m.until,m.offset=path,until,0
    if supplement is not None:
        assert resume is None and not keep and explore is None and component is None
        supplement(m)
    m.max_lp_diff=0.
    (path/"config.json").write_text(json.dumps(m.config,indent=2))
    m.audit=dict(poses="",initial_worlds="",worlds="")
    if resume:
        restore_rng(m,Path(resume))
    else:
        th.save(m.policy.state_dict(),path/"0.pt")
        np.random.seed(seed+1000)
        th.manual_seed(seed+2000)
    assert until>m.offset
    with (path/"metrics.csv").open("x",buffering=1) as f:
        m.log=csv.writer(f)
        m.log.writerow(("round steps optimizer wall cpu optimize metres vloss ploss ratio_clip std "
                        "actor critic s0 s1 s2 s3 s4 s5 E M B S changes").split())
        m.begin=time.monotonic()
        m.cpu=time.process_time()
        m.learn((until-m.offset)*SIZE, log_interval=None)
        report=dict(wall=time.monotonic()-m.begin,cpu=time.process_time()-m.cpu,**m.audit,
                    final=weights(m.policy), max_lp_diff=m.max_lp_diff, offset=m.offset, rounds=until)
        if keep:
            a,b,c,d,e=np.random.get_state()
            th.save(dict(optimizer=m.policy.optimizer.state_dict(),round=until,n_updates=m._n_updates,
                         audit=m.audit,max_lp_diff=m.max_lp_diff,rng=th.get_rng_state(),
                         np=(a,th.from_numpy(b),c,d,e)),path/"resume.pt")
        (path/"done.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    m.env.close()
    return report
