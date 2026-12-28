"""Opt-in rollout boundary checkpoints for the legacy SB3 fit functions."""
import os,time,random
from pathlib import Path
import torch
import numpy as np
from .provenance import writer,semantics,packet_ok,validate_obs,check,checksum
from .ledger import atomic
from tier1.common import safe_write,read
from approach_states import state

class Yielded(Exception):pass

def command(lane,u):
    if os.getenv('CORRECTION_RESUME') and not hasattr(lane,'bank'):
        lane.executed_actions.append(u.copy())

def observation(lane):
    return lane.space.e.obs() if lane.observation_space.shape==(64,) else lane.space.o

def lane_data(lane):
    fields={k:v for k,v in vars(lane).items() if k not in ('space','bank','rival','_np_random')}
    return dict(fields=fields,plan=lane.space.plan,physical=state(lane.space.e),rng=lane.np_random.bit_generator.state)

def restore_lane(lane,d):
    vars(lane).update(d['fields'])
    lane.np_random.bit_generator.state=d['rng']
    lane.space.begin(lane.key,d['plan'])
    for u in (lane.active if hasattr(lane,'bank') else lane.executed_actions):lane.space.advance(u)
    np.testing.assert_array_equal(state(lane.space.e),d['physical'])
    return observation(lane)

def learn(model,end,folder,rows,restore_clock=None):
    folder=Path(folder)
    if not os.getenv('CORRECTION_RESUME'):
        return model.learn(end,log_interval=None)
    seq=folder/'recover'
    seq.mkdir(exist_ok=True)
    binding=os.environ['CORRECTION_RESUME']
    env=model.env
    active=sorted([read(f) for f in seq.glob('*.json')],key=lambda d:d['steps'],reverse=True)
    for info in active:
        packet_ok(info)
        path=seq/info['file']
        if not path.exists() or checksum(path)!=info['sha']:continue
        q=torch.load(path,weights_only=False,map_location='cpu')
        check(q['binding'],binding,'rollout training registration')
        fresh=np.stack([restore_lane(e,d) for e,d in zip(env.envs,q['lanes'],strict=True)])
        validate_obs(q['obs'],fresh)
        model.policy.load_state_dict(q['policy'])
        model.policy.optimizer.load_state_dict(q['optimizer'])
        model.num_timesteps=q['steps']
        model._n_updates=q['updates']
        model._last_obs=fresh
        model._last_episode_starts=q['starts']
        rows[:]=q['rows']
        if rows and restore_clock:
            clocks=q.get('clocks') or {k:rows[-1][k] for k in ('seconds','optimizer_s')}
            restore_clock(clocks['seconds'],clocks['optimizer_s'])
        torch.set_rng_state(q['torch']);random.setstate(q['python']);np.random.set_state(q['numpy'])
        break
    else:
        if active:raise ValueError('no valid rollback state')
    if model.num_timesteps==end:return
    original=model.train
    last=time.monotonic()
    def train():
        nonlocal last
        original()
        steps=model.num_timesteps
        stop=Path(os.environ['V2_PAUSE']).is_file()
        if stop or steps==end or time.monotonic()-last>70:
            path=seq/f'{steps}.pt'
            pkt=dict(binding=binding,writer=writer(),
                clocks={k:rows[-1][k] for k in ('seconds','optimizer_s')} if rows else None,lanes=[lane_data(e) for e in env.envs],obs=model._last_obs,
                starts=model._last_episode_starts,policy=model.policy.state_dict(),optimizer=model.policy.optimizer.state_dict(),
                rows=rows,steps=steps,updates=model._n_updates,torch=torch.get_rng_state(),
                python=random.getstate(),numpy=np.random.get_state())
            safe_write(path,lambda f:torch.save(pkt,f),replace=True)
            atomic(path.with_suffix('.json'),dict(file=path.name,steps=steps,semantics=semantics(),writer=writer(),sha=checksum(path)))
            Path(os.environ['V2_HEARTBEAT']).touch()
            last=time.monotonic()
            if stop and steps<end:raise Yielded
    model.train=train
    model.learn(end-model.num_timesteps,reset_num_timesteps=not model.num_timesteps,log_interval=None)
