"""Same Walker2d measurements at the front, optional training-time and deployment cues at the back."""
from functools import lru_cache
from hashlib import sha256

import mujoco as mj
import numpy as np
import torch
from torch import nn
from torch.nn.functional import linear

from academy.environment import Lesson
from academy.exam import adjudicate
from academy.examine import safety
from academy.export import KEYS, fingerprint
from academy.projection import digest
from academy.umpire import rebuild
from extra_meet import manifest
from clinic.visitors import sensor, move

BASE = 64
WIDTH = BASE + 413
VIEWS = ("original", "preview", "full")
FIRST, SECOND, MOTOR = KEYS[::2]
PRE = slice(269,413)
LAND = slice(77,99)


@lru_cache(None)
def visitor():
    return manifest()["runners"]["walkRace"]


def combine(original, extra, mode):
    if mode not in VIEWS:
        raise ValueError(mode)
    x = np.empty(WIDTH,np.float32)
    x[:BASE] = original
    if mode=="full":
        x[BASE:] = extra
    else:
        x[BASE:] = 0.
        if mode=="preview":
            x[BASE:][LAND] = extra[LAND]
            x[BASE:][PRE] = extra[PRE]
    return x


class Senses:
    """Use a separate geometry workspace. Never change the physics solver's warm start."""

    def __init__(self, e):
        self.body = e
        assert e.record and e.skill=="race" and e.t==0
        r = self.readout = sensor(e, visitor()["cfg"], 12)
        assert (r.core_width,r.before_width,r.interval_start,r.limit)==(99,269,413,1500)

    def after_step(self):
        # Called on the PPO path where the original reward loop has advanced the body.
        e, r = self.body, self.readout
        assert r.t+1 == e.t
        r.t = e.t
        if r.next < len(r.bars):
            for tick in range((r.t-1)*4+1, (e.stop or r.t*4)+1):
                if e.trace[tick,0] <= r.bars[r.next][0]:
                    continue
                r.view.qpos[:] = e.trace[tick]
                mj.mj_fwdPosition(r.model, r.view)
                k = r.next
                r._score(r.view, tick)
                if r.next != k:
                    break


def forked(x, weight, bias):
    """Preserve the exact matrix product for the original 64 measurements."""
    a = linear(x[..., :BASE].contiguous(),weight[:, :BASE].contiguous(),bias)
    b = linear(x[..., BASE:].contiguous(),weight[:, BASE:].contiguous())
    return a+b


class Ingress(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.weight, self.bias = layer.weight, layer.bias
        assert self.weight.shape == (64, WIDTH)
        with torch.no_grad():
            self.weight[:, BASE:].zero_()

    def forward(self,x):
        return forked(x,self.weight,self.bias)


def load_into(module, parent, proof):
    state = module.state_dict()
    learned = torch.load(parent, map_location="cpu", weights_only=True)
    assert fingerprint(learned[k].numpy() for k in KEYS) == proof["mean_sha256"]
    for k in KEYS:
        if k==FIRST:
            assert state[k].shape == (64,WIDTH)
            state[k][:,:BASE] = learned[k]
            state[k][:,BASE:] = 0.
        else:
            state[k] = learned[k]
    module.load_state_dict(state, strict=True)
    actual = module.state_dict()
    for k in KEYS:
        assert torch.equal(actual[k][:,:BASE] if k==FIRST else actual[k],learned[k])


def install(model, parent, proof):
    before = {id(p) for group in model.policy.optimizer.param_groups for p in group["params"]}
    for net in (model.policy.mlp_extractor.policy_net,model.policy.mlp_extractor.value_net):
        net[0] = Ingress(net[0])
    load_into(model.policy, parent, proof)
    assert not model.policy.optimizer.state
    assert before == {id(p) for p in model.policy.parameters()}
    assert all(p.requires_grad for p in model.policy.parameters())


def policy(weights,x):
    h = forked(x,weights[KEYS[0]],weights[KEYS[1]]).tanh()
    h = linear(h,weights[KEYS[2]],weights[KEYS[3]]).tanh()
    return linear(h,weights[KEYS[4]],weights[KEYS[5]])


@lru_cache(32)
def predict(path):
    weights = torch.load(path,map_location="cpu",weights_only=True)
    for k in KEYS:
        assert torch.isfinite(weights[k]).all()
    assert weights[FIRST].shape == (64,WIDTH)

    def command(obs):
        return policy(weights,torch.from_numpy(obs)[None])[0].clamp(-1.,1.).numpy()
    return command


class Track:
    """Uninterrupted exams and state collection. Do not compute PPO rewards here."""

    def __init__(self, key, mode):
        self.e = e = Lesson(record=True,version=2)
        e.begin("race",key)
        self.sight = Senses(e)
        self.r = self.sight.readout
        self.mode = mode

    def obs(self):
        extra = self.r.obs()
        return combine(self.e.obs(),extra,self.mode),extra

    def step(self, action):
        e = self.e
        if e.stop:
            raise ValueError("Already stopped")
        move(e,self.r,action)
        if e.next<len(e.bars) and e.x>e.bars[e.next][0]:
            e.geometry()
            a, ids = e.view,e.ids
            edge = np.min(a.geom_xpos[ids,0]-abs(a.geom_xmat[ids,2])*e.halves-e.radii)
            if edge>e.bars[e.next][0]+.055:
                e.next += 1


def race(mode, act, key):
    lane = Track(key,mode)
    h = sha256()
    while not lane.e.stop:
        x,_ = lane.obs()
        u = act(x)
        h.update(u.tobytes())
        lane.step(u)
    e = lane.e
    row,bars = adjudicate(e)
    q = e.trace[:row["stop"]+1]
    assert np.isfinite(q).all()
    other = rebuild(e,q)
    assert all((b["jump"],b["hit"]>=0)==(c["jump"],c["hit"]>=0)
               for b,c in zip(bars,other,strict=True))
    check, mm = safety(e,q,bars) if row["success"] else ("","")
    return dict(**row, sweep=check,mm=mm,trace=digest(q),actions=h.hexdigest()),bars,q
