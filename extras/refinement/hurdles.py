"""Resume Wide/WideShort only after replaying an archived PPO trajectory exactly."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import random
import subprocess
from time import monotonic, time

import cloudpickle
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from archive_store import artifacts, workspace
from tier1.common import read, rows, save, safe_write, sha, stamp
from tier1_improvement.earth_extensions import equal
from tier1_improvement.hurdle_gae import DESIGN

ARCHIVE = workspace()/"athlete-budget-extensions/extras/results/artifacts/full-biped-gae-v1"
ROLLOUT = 4096
AGES = (1536,1792,2048,2304,2560,2816,3072)


class StopFit(Exception):
    pass


def packet(model):
    return dict(states=cloudpickle.dumps(model.env.envs),policy=model.policy.state_dict(),
                optimizer=model.policy.optimizer.state_dict(),torch_rng=torch.get_rng_state(),
                numpy_rng=np.random.get_state(),python_rng=random.getstate(),obs=model._last_obs,
                episode_starts=model._last_episode_starts,decisions=model.num_timesteps,
                updates=model._n_updates,progress=model._current_progress_remaining,
                total=model._total_timesteps,collector_seed=model.seed)


def restore(source, age, cls, *, historical):
    receipt=read(source/f"{age}-recovery.json")
    path=source/f"{age}-recovery.pt"
    assert sha(path)==receipt["sha256"] and receipt["decisions"]==age*ROLLOUT
    data=torch.load(path,weights_only=False,map_location="cpu")  # trusted local MuJoCo archive
    meta=read(source/"config.json")
    cfg=meta["cfg"]
    assert not any(cfg.get(k) for k in ("fixed_preview","fixed_reference","fixed_landing","fixed_flat","only_worlds"))
    assert data["collector_seed"]==cfg["seed"]
    lanes=cloudpickle.loads(data["states"])
    # PPO construction seeds the Gym API. Inject the archived lane objects after it runs.
    vec=DummyVecEnv([lambda lane=lane: lane for lane in cloudpickle.loads(data["states"])])
    width=cfg["width"]
    args=dict(meta["args"])
    floor=cfg["floor"]
    assert floor==.000009 and cfg["rounds"]==1536
    args["learning_rate"]=floor
    # SB3 calls the schedule once during construction.
    model=None
    if historical:
        args["learning_rate"]=lambda _: floor+(1.-(model.num_timesteps if model else age*ROLLOUT)/
                                             (1536*ROLLOUT))*(cfg["lr"]-floor)
    model=cls("MlpPolicy",vec,**args,policy_kwargs=dict(net_arch=dict(pi=[width]*2,vf=[width]*2),
              activation_fn=torch.nn.Tanh,log_std_init=-.5,optimizer_kwargs=dict(eps=1e-5)))
    assert model.n_envs==len(lanes) and model.n_steps*model.n_envs==ROLLOUT
    model.env.envs=lanes
    model.policy.load_state_dict(data["policy"])
    assert equal(data["policy"],torch.load(source/f"{age}.pt",weights_only=True))
    model.policy.optimizer.load_state_dict(data["optimizer"])
    model.num_timesteps=data["decisions"]
    model._n_updates=data["updates"]
    import numpy as np
    from correction.provenance import validate_obs
    observed=np.stack([e.obs() for e in lanes])
    validate_obs(data["obs"], observed)
    model._last_obs=observed
    model._last_episode_starts=data["episode_starts"]
    random.setstate(data["python_rng"])
    np.random.set_state(data["numpy_rng"])
    torch.set_rng_state(data["torch_rng"])
    return model,receipt["sha256"],cfg


def run_piece(source, start, end, target, cutoff, validation=False, *, schedule=None, ages=AGES,
              continuation_validation=False):
    begin=monotonic()
    metrics=("value_loss","policy_gradient_loss","clip_fraction","std","explained_variance","approx_kl")

    class Continued(PPO):
        def train(self):
            buf=self.rollout_buffer
            assert buf.full and np.isfinite(buf.returns).all()
            super().train()
            age=self.num_timesteps//ROLLOUT
            rewards=buf.rewards.mean()
            rate=self.policy.optimizer.param_groups[0]["lr"]
            if not validation:
                assert rate==(.000009 if schedule is None else schedule(age))
            stats=[self.logger.name_to_value["train/"+k] for k in metrics]
            rec=[age,self.num_timesteps,monotonic()-begin,rewards,buf.episode_starts.sum(),
                 (np.abs(buf.actions)>1).mean(),rate,*stats,
                 *np.sum([e.unwrapped.tallies for e in self.env.envs],axis=0)]
            writer.writerow(rec)
            assert self._n_updates == age*self.n_epochs
            timed_out=time()>=cutoff and age%32==0
            if not validation and (age in ages or timed_out):
                weights=target/f"{age}.pt"
                safe_write(weights,lambda f:torch.save(self.policy.state_dict(),f))
                path=target/f"{age}-recovery.pt"
                safe_write(path,lambda f:torch.save(packet(self),f))
                save(target/f"{age}-recovery.json",dict(age=age,decisions=self.num_timesteps,
                     sha256=sha(path),weights=sha(weights),wall_seconds=monotonic()-begin))
                print(stamp(),target.name,age,monotonic()-begin,flush=True)
            if timed_out or age==end:
                raise StopFit

    model, digest, _ = restore(source,start,Continued,historical=validation and not continuation_validation)
    if schedule is not None:
        assert not validation
        model.lr_schedule=lambda _:schedule(model.num_timesteps//ROLLOUT)
    try:
        filename=target/("validation.csv" if validation else "progress.csv")
        with filename.open("x",buffering=1) as f:
            writer=csv.writer(f)
            writer.writerow(["round","steps","wall","reward","resets","saturation","learning_rate",*metrics,
                             "earth","moon","ice","leg","episodes","falls","hits","clean"])
            try:
                model.learn((end-start)*ROLLOUT,reset_num_timesteps=False,log_interval=None)
            except StopFit:
                pass
        age=model.num_timesteps//ROLLOUT
        if validation:
            expected=torch.load(source/f"{end}.pt",weights_only=True)
            assert age==end and equal(model.policy.state_dict(),expected), (target.name,"policy parity")
            live=rows(filename)
            archive=[r for r in rows(source/"progress.csv") if start < int(r["round"]) <= end]
            assert len(live)==len(archive)==end-start
            for a,b in zip(live,archive,strict=True):
                assert all(a[k]==b[k] for k in a if k!="wall"), (target.name,a["round"])
            if continuation_validation:
                archive_state=source/f"{end}-recovery.pt"
                assert sha(archive_state)==read(archive_state.with_suffix(".json"))["sha256"]
                recovered=torch.load(archive_state,weights_only=False,map_location="cpu")
                actual=packet(model)
                for field in ("policy","optimizer","torch_rng","python_rng","decisions","updates",
                              "progress","total","collector_seed"):
                    assert equal(actual[field],recovered[field]),(target.name,field)
                for field in ("obs","episode_starts"):
                    np.testing.assert_array_equal(actual[field],recovered[field])
                a_rng,b_rng=actual["numpy_rng"],recovered["numpy_rng"]
                np.testing.assert_array_equal(a_rng[1],b_rng[1])
                assert a_rng[0]==b_rng[0] and a_rng[2:]==b_rng[2:]
                expected_lanes=cloudpickle.loads(recovered["states"])
                from approach_states import state
                for current,expected in zip(model.env.envs,expected_lanes,strict=True):
                    real,ref=current.unwrapped,expected.unwrapped
                    np.testing.assert_array_equal(state(real),state(ref))
                    assert real.t==ref.t

        return dict(source=digest,age=age,commands=(age-start)*ROLLOUT,seconds=monotonic()-begin,
                    exact=validation)
    finally:
        model.env.close()


def job(options):
    name,root,cutoff=options
    source=ARCHIVE/"fits"/name
    path=root/name
    path.mkdir()
    save(path/"config.json",read(source/"config.json"))
    parity=run_piece(source,1152,1280,path,cutoff,validation=True)
    save(path/"resume-validation.json",parity)
    print(stamp(),name,"exact policy and metrics at 1280",parity["seconds"],flush=True)
    if time() < cutoff:
        fit=run_piece(source,1536,3072,path,cutoff)
    else:
        fit=dict(commands=0,age=1536,seconds=0)
    result=dict(name=name,validation=parity,fit=fit)
    save(path/"done.json",result)
    return result


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--workers",type=int,default=6)
    ap.add_argument("--cutoff",type=float,required=True)
    opts=ap.parse_args()
    root=artifacts("three-hour-hurdles",expected=3<<30)
    root.mkdir()
    names=[f"{seed}-{arm}" for seed in DESIGN["training_seeds"] for arm in DESIGN["lambda"]]
    save(root/"registration.json",dict(code=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        jobs=names,ages=AGES, cutoff=opts.cutoff,started=stamp(),learning_rate=.000009,
        validation="Restore update 1152, replay original schedule through 1280, verify exact training metrics and actor-critic tensors. Extend from the checksum-bound update 1536 recovery."))
    begin=monotonic()
    with ProcessPoolExecutor(opts.workers) as pool:
        results=list(pool.map(job,[(n,root,opts.cutoff) for n in names]))
    save(root/"complete.json",dict(seconds=monotonic()-begin,results=results,finished=stamp()))


if __name__=="__main__":
    main()
