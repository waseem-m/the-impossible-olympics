"""A strong control. Continue each selected PPO actor and critic on single-outcome feedback."""
from argparse import ArgumentParser
import csv
import json
from multiprocessing import get_context
from pathlib import Path
from time import monotonic,process_time

import numpy as np
import stable_baselines3 as sb
from stable_baselines3.common.vec_env import DummyVecEnv
import torch

from choices import access,core as c,refine as r
from rival import game as g

MARKS = (80,320)
PER = g.BATCH*g.STEPS


class Counted(g.Timing):
    def __init__(self,bank):
        super().__init__(bank,"state")
        self.hits = np.zeros((len(bank.keys),len(c.GRID)),np.int32)

    def step(self,act):
        x,y,end,cut,info = super().step(act)
        if end:
            self.hits[self.i,info["time_index"]] += 1
        return x,y,end,cut,info


def fit(job):
    root,dest,seed,marks = job
    start,cpu = monotonic(),process_time()
    folder,meta = r.base(root/"grid","state",seed)
    assert access.REQUIRED["rival/game.py"]==meta["source"]
    assert root.resolve()==g.OUT.resolve()
    initial = torch.load(folder/"final.pt",weights_only=True,map_location="cpu")
    path = dest/str(seed)
    path.mkdir(parents=True,exist_ok=False)
    school = g.load("leg","school")
    lanes = DummyVecEnv([lambda:Counted(school) for _ in range(g.BATCH)])
    cfg = dict(meta["settings"],seed=200000+seed)
    net = dict(net_arch=dict(pi=[32,32],vf=[32,32]),activation_fn=torch.nn.Tanh,
               optimizer_kwargs={"eps":1e-5})
    labels = ("approx_kl","clip_fraction","entropy_loss","value_loss","policy_gradient_loss")
    grades = []
    counts = {}

    class Logged(sb.PPO):
        def train(self):
            assert self.rollout_buffer.full and np.isfinite(self.rollout_buffer.returns).all()
            super().train()
            epoch = self.num_timesteps//PER
            assert self._n_updates==epoch*6
            losses = [self.logger.name_to_value["train/"+k] for k in labels]
            assert np.isfinite(losses).all()
            tape.writerow([epoch,self.num_timesteps,sum(e.episodes for e in lanes.envs),
                           round(monotonic()-start,4),*losses])
            if epoch in marks:
                stream.flush()
                point = path/f"{epoch}.pt"
                torch.save(self.policy.state_dict(),point)
                queries = sum(e.hits for e in lanes.envs)
                assert queries.sum()==sum(e.episodes for e in lanes.envs)
                counts[str(epoch)] = queries
                grads = epoch*cfg["n_epochs"]*PER//cfg["batch_size"]
                assert all(int(state["step"])==grads for state in self.policy.optimizer.state.values())
                grades.append(dict(rollouts=epoch,decisions=self.num_timesteps,queries=int(queries.sum()),
                                   distinct=int((queries>0).sum()),updates=grads,
                                   presentations=grads*cfg["batch_size"],file=c.sha(point)))
                print(seed,epoch,grades[-1]["queries"],grades[-1]["distinct"],flush=True)

    model = Logged("MlpPolicy",lanes,policy_kwargs=net,**cfg)
    model.policy.load_state_dict(initial,strict=True)
    assert not model.policy.optimizer.state
    assert all(torch.equal(w,initial[k]) for k,w in model.policy.state_dict().items())
    assert model.lr_schedule(0.)==.001 and model.clip_range(0.)==.2 and model.target_kl is None
    for k,v in cfg.items():
        if k not in ("clip_range","learning_rate","device"):
            assert getattr(model,k)==v
    assert str(model.policy)==meta["model"]
    with (path/"progress.csv").open("x") as stream:
        tape = csv.writer(stream,lineterminator="\n")
        tape.writerow(["rollouts","decisions","queries","seconds",*labels])
        model.learn(marks[-1]*PER)
    lanes.close()
    assert model.num_timesteps==marks[-1]*PER
    with (path/"selected.npz").open("xb") as f:
        np.savez_compressed(f,**counts)
    receipt = dict(seed=seed,initial=meta["final"],settings=cfg,steps=grades,
                   source=c.sha(Path(__file__)),engine=access.REQUIRED,log=c.sha(path/"progress.csv"),
                   counts=c.sha(path/"selected.npz"),seconds=monotonic()-start,cpu=process_time()-cpu,
                   sb3=sb.__version__,torch=torch.__version__)
    (path/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    return seed,round(receipt["seconds"],2)


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--tiny",action="store_true")
    args = p.parse_args()
    args.dest.mkdir(parents=True,exist_ok=False)
    seeds,marks = (r.SEEDS[:1],(1,2)) if args.tiny else (r.SEEDS,MARKS)
    jobs = [(args.root,args.dest,s,marks) for s in seeds]
    with get_context("fork").Pool(args.workers) as pool:
        for line in pool.imap_unordered(fit,jobs):
            print("continued",*line,flush=True)
