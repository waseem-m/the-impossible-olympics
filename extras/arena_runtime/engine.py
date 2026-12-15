"""On-demand CPU inference and native MuJoCo integration in independent lanes."""
from dataclasses import asdict
import hashlib
import math
import numpy as np
import mujoco as mj

from aquatics import Pool
from measure import judge,sample_bars
from meet import capsules
from running import Run
from arena_runtime.settings import DEFAULT


def hash_arrays(*values):
    h = hashlib.sha256()
    for v in values:
        h.update(np.ascontiguousarray(v).tobytes())
    return h.hexdigest()


class Track(Run):
    def __init__(self,ticket,entry):
        self.entry = entry
        self.layout = ticket.course()
        self.knobs = DEFAULT
        super().__init__(entry.cfg,ticket.seconds)
        self.reset(options=dict(key=ticket.key,height=ticket.level,event="earth"))
        self.schedule = {}   # The shared clock owns all changes in this exhibition.
        self.collect = True
        if self.cat:
            motor = [self.model.actuator(n).id for n in ("bthigh","bshin","bfoot")]
            assert motor==[0,1,2]
        self.torso = self.model.body("torso").id
        assert not self.cfg.get("hold",1)>1 and self.link is None

    def _load(self,x0):
        # One physical layout for every athlete, independent of the policy's sensors.
        self.bars = self.layout
        super()._load(x0)

    def apply(self,knobs,upcoming):
        self.knobs = knobs
        g,f,p = knobs.actual()
        self.model.opt.gravity[2] = self.gravity*g
        self.model.geom_friction[:,0] = self.coeff*f
        # Run.step attenuates the left biped drive. Cat rear motors are indices 0..2.
        self.w = 0 if self.cat else knobs.world
        self.motor = p
        self.plan = tuple((round(when/(1000*self.dt)),w) for when,w in upcoming)
        return self.obs()

    def obs(self):
        if self.entry.mode=="academy":
            return academy_view(self)
        if self.entry.mode in ("raw","shared","partner"):
            raw = np.empty(18,np.float32)
            raw[:8] = self.data.qpos[1:]
            raw[8:17] = self.data.qvel.clip(-10,10)
            raw[17] = 1.-self.t/self.limit
            return raw
        o = super().obs()
        levels = self.knobs.actual()
        if self.cat:
            o[17:20] = np.subtract(levels,1.)
            if self.reference is not None:
                n = self.reference_width
                o[n+17:n+20] = o[17:20]*o[2*n]
        elif not self.parent and not self.track and not self.blind:
            # The original encoder handles one named world. For custom combinations,
            # retain each continuous gauge and each active feature block.
            for j,v in enumerate(levels):
                o[18+j] = self.gain*(v-1.)
                if self.enrich and v!=1.:
                    i = 21+18*j
                    o[i:i+18] = o[:18]*self.gain
                if self.balance_readings and v!=1.:
                    block = o[self.core_width:].reshape(8,8)
                    block[j+1] = block[0]
        return o


def academy_view(e):
    """Forward command in the Academy's 64-dimensional observation convention."""
    q,v = e.data.qpos,e.data.qvel
    o = np.zeros(64,np.float32)
    o[0],o[1] = (q[1]-1.2)/.25,q[2]/.4
    o[2:8] = q[3:]/.65
    o[8:11] = v[0]/4.,v[1]/2.5,v[2]/4.
    o[11:17] = v[3:]/9.
    o[17] = 1.-e.t/e.limit
    if e.next<len(e.bars):
        x,h = e.bars[e.next]
        gap = x-e.x
        if -1.8<gap<3.6:
            o[22:25] = 1.,gap*.5,h*3.
            b = min(12.9999,(gap+1.8)*2.4)
            i = int(b)
            o[25+i:27+i] = 1-b+i,b-i
            b = min(10.9999,max(0.,2.5+gap/max(1.5,v[0])*10.))
            i = int(b)
            o[39+i:41+i] = 1-b+i,b-i
            o[51:63] = o[39:51]*o[9]
            o[63] = o[0]
    return o


class Lane:
    def __init__(self,ticket,entry):
        self.ticket,self.entry = ticket,entry
        self.policy = entry.load()
        self.pool = ticket.pool
        if self.pool:
            self.e = Pool(entry.cfg,ticket.seconds)
            self.obs,_ = self.e.reset(options=dict(key=ticket.key))
            self.fluid = self.e.model.opt.density,self.e.model.opt.viscosity
        else:
            self.e = Track(ticket,entry)
            self.e.tap = self.sample
        e = self.e
        self.m,self.d = e.model,e.data
        self.view = mj.MjData(self.m)
        self.ids = np.arange(1,self.m.ngeom) if self.pool else e.ids
        self.dt = round(1000*self.m.opt.timestep)
        self.period = round(1000*e.dt)
        assert self.period in (8,40,50) and self.dt in (2,10)
        assert self.period*e.limit==ticket.end
        self.q = [self.d.qpos.copy()]
        self.initial = hash_arrays(self.d.qpos,self.d.qvel)
        self.xy = [(0.,0.)] if self.pool else []
        self.calls = 0
        self.done = False
        self.cmd = hashlib.sha256()
        self.states = hashlib.sha256()
        self.audit = None
        self.force = 0
        self.changes = []
        self.last_obs = self.last_action = None

    @property
    def ms(self):
        return self.e.t*self.period

    def sample(self,e,t):
        assert len(self.q)==t
        self.q.append(self.d.qpos.copy())

    def change(self,knobs,upcoming,push):
        if self.done:
            return
        self.knobs = knobs
        self.force = push
        if self.pool:
            self.m.opt.density = self.fluid[0]*knobs.density/100.
            self.m.opt.viscosity = self.fluid[1]*knobs.viscosity/100.
            self.m.opt.wind[0] = knobs.current/100.
        else:
            self.obs = self.e.apply(knobs,upcoming)
            self.d.xfrc_applied[self.e.torso,0] = push
        self.changes.append((self.ms,asdict(knobs),push))

    def swim(self,u):
        # Same native four RK4 steps and COM readout as Pool.step. Save every pose.
        body = self.e.body
        self.d.ctrl[:] = u
        for _ in range(4):
            mj.mj_step(self.m,self.d)
            self.q.append(self.d.qpos.copy())
            self.view.qpos[:] = self.d.qpos
            mj.mj_kinematics(self.m,self.view)
            mj.mj_comPos(self.m,self.view)
            x,y = self.view.subtree_com[1,:2]
            self.xy.append((float(x-self.e.x0),float(y-self.e.y0)))
        body.t += 1
        mj.mj_kinematics(self.m,self.d)
        mj.mj_comPos(self.m,self.d)
        self.done = self.e.t>=self.e.limit
        self.obs = self.e.encode(body.obs())

    def decide(self):
        assert not self.done and self.calls==self.e.t
        self.last_obs = self.obs
        u = self.policy(self.obs)
        if u.shape!=(self.m.nu,) or not np.isfinite(u).all() or (abs(u)>1.).any():
            raise ValueError("Incompatible motor output from "+self.entry.title)
        self.last_action = u
        self.calls += 1
        if self.pool:
            self.swim(u)
        else:
            executed = u
            if self.e.cat and self.knobs.drive!=100:
                executed = u.astype(float)
                executed[:3] *= self.e.motor
            self.obs,_,self.done,_,_ = self.e.step(executed)
        if not np.isfinite(self.d.qpos).all() or abs(self.d.time-self.ms/1000.)>1e-7:
            raise ArithmeticError("Invalid MuJoCo state or clock")
        for v in (self.last_obs,u,self.d.ctrl):
            self.cmd.update(v.tobytes())
        for v in (self.d.qpos,self.d.qvel):
            self.states.update(v.tobytes())
        assert len(self.q)==self.ms//self.dt+1

    def advance(self,ms):
        while not self.done and self.ms<ms:
            self.decide()

    def position(self,ms):
        j = min(len(self.q)-1,ms//self.dt)
        if self.pool:
            return self.xy[j]
        return float(self.q[j][0]-self.e.x0),0.

    def shape(self,ms):
        q = self.q[min(len(self.q)-1,ms//self.dt)]
        self.view.qpos[:] = q
        mj.mj_fwdPosition(self.m,self.view)
        if self.pool:
            return capsules(self.m,self.view,self.ids,[0,1],[self.e.x0,self.e.y0])
        return capsules(self.m,self.view,self.ids,[0,2],[self.e.x0,0.])

    def result(self):
        if self.audit is not None:
            return self.audit
        if not self.done:
            raise ValueError("Race still in progress")
        e = self.e
        q = np.stack(self.q)
        assert self.calls==e.t
        distance = self.position(self.ms)[0]
        assert abs(distance-e.x)<1e-8
        bars = [] if self.pool or not e.bars else judge(e,q,*sample_bars(e,q))
        fell = bool(not self.pool and e.fallen)
        legal = bool(not fell and self.ms==self.ticket.end and all(b["jump"] for b in bars))
        self.audit = dict(name=self.entry.title,weights=self.entry.digest,
            controller=self.entry.fingerprint,body=self.entry.body,initial=self.initial,calls=self.calls,
            substeps=len(q)-1,commands=self.cmd.hexdigest(),states=self.states.hexdigest(),
            trace=hash_arrays(q),stop_ms=self.ms,fall=fell,metres=distance,
            mm=math.floor(distance*1000+.5),legal=legal,changes=self.changes,bars=bars)
        return self.audit
