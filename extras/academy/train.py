"""CPU PPO. Every slot counts exactly 32,768 sampled decisions, including falls."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from multiprocessing import get_context
from time import monotonic
import mujoco
import numpy as np
import stable_baselines3 as sb
from stable_baselines3.common.vec_env import DummyVecEnv
import torch
from academy.environment import Lesson, HOME, OUT, LESSONS
from academy import timetable
from running import WALK_XML

SLOT = 32768
BATCH = 2048
STREAMS = 16
SPAN = SLOT//STREAMS


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def schedule(name, slots, seed):
    if name in LESSONS:
        return [name]*slots
    return timetable.schedule(name, slots, seed)


class Practice(Lesson):
    def __init__(self, order, seed, lane, version):
        super().__init__(version=version)
        self.order = order
        self.counter = 0
        self.lane = lane
        self.student = seed
        self.episodes = Counter()
        self.stats = Counter()
        self.presented = np.zeros(len(LESSONS),dtype=np.int64)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        slot = min(self.counter//SPAN, len(self.order)-1)
        task = self.order[slot]
        serial = self.episodes[task]
        self.episodes[task] += 1
        key = int(np.random.SeedSequence([773, self.student, self.lane, LESSONS.index(task),
                                         serial]).generate_state(1)[0])+10_000_000
        return self.begin(task, key), {}

    def step(self, action):
        o,r,end,_,info = super().step(action)
        self.counter += 1
        self.presented[LESSONS.index(self.skill)] += 1
        cut = not end and self.counter % SPAN == 0
        if end or cut:
            self.stats.update(dict(episodes=1,falls=int(self.fallen),cuts=int(cut),
                                   metres=self.x,hits=len(self.hits),passages=self.next,
                                   full=int(end and not self.fallen),peak=self.best,
                                   changes=self.supports))
        return o,r,end,cut,info


def fit(job):
    args, name, seed = job
    torch.set_num_threads(1)
    start = monotonic()
    out = OUT/args.group/f"{name}-{seed}"
    out.mkdir(parents=True)
    order = schedule(name, args.slots, seed)
    assert len(order)==args.slots
    updates = len(order)*SLOT//BATCH
    marks = ({i*args.slots//128 for i in timetable.snapshots(name)}
             if name in timetable.ARMS else set())
    def rate(remaining):
        if args.floor == args.lr:
            return args.lr
        return args.floor+(args.lr-args.floor)*min(1.,remaining/(1.-args.hold))
    settings = dict(n_steps=BATCH//STREAMS, batch_size=args.batch, n_epochs=args.epochs,
                    gamma=args.gamma, gae_lambda=args.lam, clip_range=.2, ent_coef=0.,
                    vf_coef=.5, max_grad_norm=.5, normalize_advantage=args.normalize,
                    device="cpu", seed=seed, use_sde=False)
    vec = DummyVecEnv([lambda i=i: Practice(order, seed, i, args.version) for i in range(STREAMS)])
    metrics = "value_loss policy_gradient_loss approx_kl clip_fraction std explained_variance".split()
    stats = "episodes falls cuts metres hits passages full peak changes".split()
    class Audit(sb.PPO):
        def train(self):
            i = self.num_timesteps//BATCH
            b = self.rollout_buffer
            assert b.full and np.isfinite(b.returns).all()
            super().train()
            assert self._n_updates == i*args.epochs
            assert math.isclose(self.policy.optimizer.param_groups[0]["lr"], rate(1-i/updates))
            m = [self.logger.name_to_value["train/"+k] for k in metrics]
            assert np.isfinite(m[:-1]).all()
            slot = (i-1)*BATCH//SLOT
            st = [sum(env.stats[k] for env in vec.envs) for k in stats]
            for env in vec.envs:
                env.stats.clear()
            log.writerow([i,self.num_timesteps,round(monotonic()-start,3),order[slot],
                          b.rewards.mean(),np.mean(abs(b.actions)>1),*m,*st])
            if i*BATCH%SLOT == 0:
                assert all(e.counter == (slot+1)*SPAN for e in vec.envs)
                fp.flush()
                if (slot+1)%args.interval == 0 or i==updates or slot+1 in marks:
                    torch.save(self.policy.state_dict(),out/f"{slot+1}.pt")
                    print(name,seed,slot+1,order[slot],round(monotonic()-start,1),flush=True)
    net = dict(net_arch=dict(pi=[64,64],vf=[64,64]), activation_fn=torch.nn.Tanh,
               log_std_init=math.log(args.std), optimizer_kwargs=dict(eps=1e-5))
    model = Audit("MlpPolicy", vec, **settings, learning_rate=rate, policy_kwargs=net)
    assert model.n_envs==STREAMS and model.clip_range(1.)==.2 and model.clip_range_vf is None
    assert model.target_kl is None and not model.policy.squash_output
    for k,v in settings.items():
        if k not in ("clip_range","device"):
            assert getattr(model,k)==v
    torch.save(model.policy.state_dict(),out/"0.pt")
    meta = dict(settings=settings,options=vars(args),order=order,torch=torch.__version__,
                sb3=sb.__version__,mujoco=mujoco.__version__,model=str(model.policy),
                initial=sha(out/"0.pt"),xml=sha(WALK_XML),
                source={k:sha(HOME/k) for k in ["environment.py","train.py","timetable.py"]})
    (out/"setup.json").write_text(json.dumps(meta,indent=2))
    with (out/"progress.csv").open("x") as fp:
        log = csv.writer(fp,lineterminator="\n")
        log.writerow(["update","steps","wall","skill","reward","saturation",*metrics,*stats])
        model.learn(updates*BATCH)
    assert model.num_timesteps == len(order)*SLOT
    exposure = sum(e.presented for e in vec.envs)
    assert exposure.tolist()==[order.count(task)*SLOT for task in LESSONS]
    (out/"complete.json").write_text(json.dumps(dict(decisions=dict(zip(LESSONS,exposure.tolist())),
        episodes=sum((e.episodes for e in vec.envs),Counter())-Counter({order[-1]:STREAMS}),
        wall=monotonic()-start,final=sha(out/f"{len(order)}.pt")),indent=2))
    vec.close()
    return name,seed,round(monotonic()-start,1)


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("group")
    p.add_argument("--arms",nargs="+",required=True)
    p.add_argument("--seeds",nargs="+",type=int,required=True)
    p.add_argument("--workers",type=int,default=12)
    p.add_argument("--slots",type=int,default=48)
    p.add_argument("--interval",type=int,default=8)
    p.add_argument("--std",type=float,default=.50)
    p.add_argument("--lr",type=float,default=.00032)
    p.add_argument("--floor",type=float,default=.00032)
    p.add_argument("--hold",type=float,default=0.)
    p.add_argument("--batch",type=int,default=256)
    p.add_argument("--epochs",type=int,default=7)
    p.add_argument("--gamma",type=float,default=.99)
    p.add_argument("--lam",type=float,default=.955)
    p.add_argument("--normalize",action="store_true")
    p.add_argument("--version",type=int,default=1)
    return p.parse_args()


if __name__ == "__main__":
    a = parse()
    jobs = [(a,n,s) for s in a.seeds for n in a.arms]
    assert len(set((n,s) for _,n,s in jobs))==len(jobs)
    with get_context("fork").Pool(a.workers) as pool:
        for item in pool.imap_unordered(fit, jobs):
            print("complete",*item,flush=True)
