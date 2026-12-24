"""Tiny same-topology CPU/CUDA timing check, separate from scientific fits."""
from time import monotonic

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from archive_store import artifacts
from tier1.common import save,stamp,versions
from tier1.lane import Lane
from tier1.train import settings


def trial(device,seed):
    opts=dict(settings("biped",seed),device=device)
    started=monotonic()
    phase=dict(rollout=0.,optimizer=0.)

    def sync():
        if device=="cuda":
            torch.cuda.synchronize()

    class Measured(PPO):
        def train(self):
            sync()
            t=monotonic()
            super().train()
            sync()
            phase["optimizer"]+=monotonic()-t

        def collect_rollouts(self,*args,**kw):
            sync()
            t=monotonic()
            valid=super().collect_rollouts(*args,**kw)
            sync()
            phase["rollout"]+=monotonic()-t
            return valid

    v=DummyVecEnv([lambda i=i: Lane("biped","T1",seed,i) for i in range(6)])
    try:
        p=Measured("MlpPolicy",v,learning_rate=.0001,**opts,
                   policy_kwargs=dict(net_arch=dict(pi=[64,64],vf=[64,64]),activation_fn=torch.nn.Tanh))
        sync()
        setup=monotonic()-started
        t=monotonic()
        p.learn(9_000,log_interval=None)
        sync()
        return dict(device=device,seed=seed,decisions=p.num_timesteps,seconds=monotonic()-t,
                    setup_seconds=setup,**phase)
    finally:
        v.close()


if __name__=="__main__":
    path=artifacts("overnight-hardware")
    path.mkdir()
    start=stamp()
    order=[("cpu",198851),("cpu",198852)]
    name=None
    if torch.cuda.is_available():
        name=torch.cuda.get_device_name()
        order=[("cpu",198851),("cuda",198851),("cuda",198852),("cpu",198852)]
    r=[trial(device,seed) for device,seed in order]
    save(path/"complete.json",dict(benchmarks=r,started=start,finished=stamp(),gpu=name,software=versions()))
