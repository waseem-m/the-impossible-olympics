"""Use the original PPO worker, including its exact simulator restore path."""
import hashlib
import json
import time
from unittest.mock import patch

import numpy as np
import torch

from finish_line import practice
from finish_line.data import freeze
from fixed_race.distill_hpo import check_packets
from hpo import fit
from tier1.common import of_state, read, safe_write, save, sha, stamp
from .core import (END, PROBE, SEEDS, TRAIN_STOP, folder, previous, spec, verify_checkpoint)


def train(out, p, w, s, age):
    path = folder(out, p, w, s, age)
    assert w != 64 or age > END
    job = spec(p, w, s)
    freeze(path/'job.json', job)
    if w == 64:
        # Never write, link, or resume in the original control directory.
        src = previous(p, s)
        for name in ('init.json', f'state-{END}.pt', f'state-{END}.json'):
            if not (path/name).exists():
                safe_write(path/name, lambda f: f.write((src/name).read_bytes()))
            assert sha(path/name) == sha(src/name)
    practice.train(path, age)
    if time.time() < TRAIN_STOP:
        verify_checkpoint(path, age)
        assert read(path/'init.json') == read(previous(p, s)/'init.json')


def trial(job):
    # No update. Compare actions, rewards, observations and simulator state, not values.
    with patch.object(fit, 'make_environment', practice.environment):
        m = fit.create(job)
    p = m.policy
    actor = {k:v for k,v in p.state_dict().items() if k.startswith(fit.ACTOR_PREFIXES)}
    assert all(torch.equal(actor[k], v) for k,v in fit.checkpoint_actor_source(job['parent']).items()
               if k.startswith(fit.ACTOR_PREFIXES))
    assert p.mlp_extractor.value_net[0].out_features == job['cfg']['critic']
    m._setup_learn(total_timesteps=practice.STRIDE)
    blob = hashlib.sha256()
    x = m._last_obs
    with torch.no_grad():
        for _ in range(512):
            u = p(torch.as_tensor(x))[0].numpy()
            x, reward, done, _ = m.env.step(np.clip(u, -1., 1.))
            for item in (u, x, reward, done):
                blob.update(item.tobytes())
        for env in m.env.envs:
            blob.update(np.asarray(fit.physics_state(env)).tobytes())
    m.env.close()
    return of_state(actor), blob.hexdigest()


def preflight(out, parent, width):
    start = time.monotonic()
    torch.set_num_threads(1)
    s = SEEDS[0]
    path = out/'preflight'/f'{parent}-{width}'
    base = spec(parent, 64, s)
    job = spec(parent, width, s)
    assert dict(job, cfg=dict(job['cfg'], critic=64)) == base
    left, right = trial(base), trial(job)
    assert left == right and left[0] == read(previous(parent, s)/'init.json')['actor']
    stride = practice.STRIDE
    for mode, ends in [('split', [stride, 2*stride]), ('whole', [2*stride]), ('control', [2*stride])]:
        p = path/mode
        freeze(p/'job.json', base if mode == 'control' else job)
        for end in ends:
            if not (p/f'cost-{end}.json').exists():
                practice.train(p, end)
    check_packets(*(path/m/f'state-{2*stride}.pt' for m in ('whole','split')))
    def trace(p):
        rows = [json.loads(x) for x in (p/'updates.jsonl').read_text().splitlines()[:2]]
        assert len(rows) == 2
        return [{k:v for k,v in x.items() if k != 'optimizer_seconds'} for x in rows]
    assert trace(path/'control') == trace(previous(parent, s))
    save(path/'pass.json', dict(actor=left[0], rollout=left[1], exact_recovery=2*stride,
         control_updates=2, seconds=time.monotonic()-start, at=stamp()))


def phases(positions, bars):
    # Kinematic windows relative to the nearest bar, not a contact classifier.
    x = np.asarray(positions)[:,None] - np.array([b[0] for b in bars])
    d = x[np.arange(len(x)), np.argmin(abs(x), axis=1)]
    return np.where(abs(d)<=.35, 'crossing', np.where((d<0)&(d>=-1.85), 'approach',
                    np.where((d>0)&(d<=1.85), 'landing', 'other')))


def errors(predicted, observed):
    diff = predicted-observed
    v = np.var(observed)
    return dict(n=len(diff), rmse=float(np.sqrt(np.mean(diff**2))), bias=float(np.mean(diff)),
                explained_variance=float(1.-np.var(diff)/v) if v>1e-10 else None)


PROBE_COUNT=16

def probe(path, age, target):
    """On-policy Monte Carlo under frozen noisy actors. Never a routing metric."""
    start = time.monotonic()
    torch.set_num_threads(1)
    job = read(path/'job.json')
    state = path/f'state-{age}.pt'
    assert sha(state) == read(state.with_suffix('.json'))['sha']
    packet = torch.load(state, weights_only=False, map_location='cpu')
    assert packet['job_sha'] == fit.digest(job) and packet['age'] == age
    with patch.object(fit,'make_environment',practice.environment):
        m = fit.create(job)
    actor = m.policy
    actor.load_state_dict(packet['policy'])
    m.env.close()
    parent = fit.checkpoint_actor_source(job['parent'])
    drift = sum(float((v-parent[k]).square().sum()) for k,v in packet['policy'].items()
                if k.startswith(fit.ACTOR_PREFIXES))**.5
    results = []
    with torch.no_grad():
        for i in range(PROBE_COUNT):
            lane = practice.Practice(job, i%8)
            lane.key = PROBE+i
            lane.tier = 'hard' if i%2 else 'ordinary'
            lane.bars = practice.course(lane.key, lane.tier, lane.n, job['arm']=='C')
            lane.active = []
            x = lane.begin()
            torch.manual_seed(PROBE+i)
            pos, preds = [], []
            while True:
                u, value, _ = actor(torch.as_tensor(x, dtype=torch.float32)[None])
                pos.append(float(lane.space.e.data.qpos[0]-lane.space.e.x0))
                preds.append(float(value[0,0]))
                x, reward, done, _, _ = lane.step(u[0].clamp(-1,1).numpy())
                if done:
                    break
            # Gamma is one and the sole nonzero reward is terminal.
            results.append((np.array(preds), np.full(len(preds), reward), phases(pos, lane.bars)))
            lane.close()
    pred, actual, phase = (np.concatenate(items) for items in zip(*results))
    grouped = {g:errors(pred[phase==g], actual[phase==g]) for g in np.unique(phase)}
    save(target, dict(at=stamp(), age=age, state=sha(state), actor_delta_l2=drift, phases=grouped,
         episodes=len(results), returns=[float(x[1][0]) for x in results],
         seconds=time.monotonic()-start, **errors(pred,actual)))
