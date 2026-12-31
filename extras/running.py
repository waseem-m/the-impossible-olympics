"""Same two locomotors as Live. Obstacles and world changes enter MuJoCo."""
from functools import lru_cache
from pathlib import Path
import math
import gymnasium as gym
import mujoco as mj
import numpy as np
from actors import BASE
from meet import GEOMS, create
from pilots import reset_key
from walk import CENTRE, SCALE

WORLDS=("earth","moon","ice","leg")
EVENTS=(*WORLDS,"mix")
LEVELS=(1.,.25,.05,.35)
CAT_XML=BASE.parent/"vendor/gymnasium/envs/mujoco/assets/half_cheetah.xml"
WALK_XML=BASE/"models/walker2d.xml"
WALK_GEOMS=("torso_geom","thigh_geom","leg_geom","foot_geom","thigh_left_geom","leg_left_geom","foot_left_geom")


def worlds(event,n):
    if event=="earth":
        return ((0,0),)
    if event=="mix":
        return ((0,0),(n//4,1),(n//2,2),(3*n//4,0))
    return ((0,0),(n//4,WORLDS.index(event)),(3*n//5,0))


def shifted(event,n,offset=0):
    """Translate announced switches in time without altering their separation."""
    if event not in EVENTS[1:] or type(offset) is not int:
        raise ValueError("Expected a changing event and an integer decision offset")
    plan=tuple((k+offset if k else 0,w) for k,w in worlds(event,n))
    if plan[1][0]<250 or plan[-1][0]+250>n:
        raise ValueError("Allow two seconds for warning and for recovery")
    return plan


def changes(cfg,key,n):
    """A blind and an informed learner draw from the same schedule generator."""
    train=cfg.get("course","varied")
    if train=="earth":
        return ((0,0),)
    rng=np.random.default_rng([628,99,key])
    if "move_by" in cfg:
        limit=cfg["move_by"]
        assert limit in (0,200) and not cfg.get("scheduled") and not cfg.get("early")
        return shifted(train,n,int(rng.integers(-limit,limit+1)))
    if cfg.get("scheduled"):
        event=train
        if event=="varied":
            event=str(rng.choice(["earth","mix","moon","moon","leg","leg","ice","ice"]))
        plan=worlds(event,n)
        # Some practice runs begin closer to the first announced change.
        # Every transition is generated online by the current policy.
        if cfg["scheduled"]>rng.random() and len(plan)>1:
            offset=int(rng.integers(80,550))
            plan=((0,0),)+tuple((i-offset,w) for i,w in plan[1:])
        return plan
    if cfg.get("early",False):
        # Exposure early in the episode prevents falls on Earth from
        # censoring almost all practice under the altered conditions.
        w=int(rng.integers(1,4)) if train=="varied" else WORLDS.index(train)
        if rng.random()<.12:
            return ((0,0),)
        a=int(rng.integers(25,480))
        b=int(rng.integers(a+160,a+1050))
        f=int(rng.integers(1,4)) if train=="varied" else w
        start=((0,w),) if rng.random()<.45 else ((0,0),(a,w))
        return start+((b,0),(b+300,f),(max(b+560,2180),0))
    if train=="varied":
        train=rng.choice(["earth","mix","moon","moon","ice","ice","leg","leg"])
    if train=="earth":
        return ((0,0),)
    if train=="mix":
        return ((0,0),(int(rng.integers(200,720)),1),(int(rng.integers(950,1450)),2),
                (int(rng.integers(1650,2100)),0))
    w=WORLDS.index(train)
    a=int(rng.integers(50,860))
    b=int(rng.integers(1180,2110))
    return ((0,0),(a,w),(b,0)) if rng.random()<.8 else ((0,w),(b,0))


@lru_cache(None)
def base(cat):
    return (CAT_XML if cat else WALK_XML).read_text()


def course(key,seconds,level):
    low=create("Hurdles",key,seconds=seconds).obstacles
    if level=="low":
        return low
    if level not in ("high","varied","tower","middle"):
        raise ValueError("Unknown course")
    heights={"high":(30,42),"middle":(18,30),"tower":(45,55),"varied":(10,42)}
    lo,hi=heights[level]
    rng=np.random.default_rng([973461,key])
    return tuple((x,int(rng.integers(lo,hi+1))/100) for x,_h in low)


HEIGHT_BANDS=((10,14),(15,19),(20,24),(25,28),(29,33),(34,37),(38,42))


def order_bars(bars,key,arrangement):
    """At fixed key the two tracks are permutations of the same seven heights."""
    assert len(bars)==7 and arrangement in ("rise","shuffle")
    gen=np.random.default_rng([205812,key])
    heights=[int(gen.integers(a,b+1))/100. for a,b in HEIGHT_BANDS]
    order=list(range(7))
    if arrangement=="shuffle":
        gen.shuffle(order)
    return tuple((x,heights[i]) for i,(x,_) in zip(order,bars)),tuple(order)


def compile_track(cat,bars,x0):
    # Static boxes must be compiled in place so the collision tree agrees
    # with the drawing. Identical dimensions and material to Live.Hurdles.
    geoms=''.join(f'<geom name="gate{i}" type="box" pos="{x+x0} 0 {h/2}" '
                  f'size=".055 .35 {h/2}" conaffinity="1" contype="1" friction=".4 .1 .1"/>'
                  for i,(x,h) in enumerate(bars))
    xml=base(cat).replace("</worldbody>",geoms+"</worldbody>")
    model=mj.MjModel.from_xml_string(xml)
    if cat:
        model.opt.disableflags|=int(mj.mjtDisableBit.mjDSBL_WARMSTART)
    return model


def foot_risk(edge,low,half_x,height,room):
    """Soft rectangular envelope of a foot relative to a known obstacle.

    The half extent accounts for the pitch of the capsule. This function
    is only an optional task cost. MuJoCo still uses rounded capsule ends.
    """
    dx=max(0.,abs(edge)-half_x-.055)
    dz=max(0.,low-height)
    separation=math.sqrt(dx*dx+dz*dz)
    return max(0.,1.-separation/room)**2


class Run(gym.Env):
    def __init__(self,cfg,seconds=20):
        self.cfg=cfg
        self.task=cfg["task"]
        assert self.task in ("cat","walk","physics")
        self.cat=self.task=="cat"
        self.seconds=seconds
        self.skip=5 if self.cat else 4
        self.dt=.05 if self.cat else .008
        self.limit=round(seconds/self.dt)
        self.track=self.task!="physics"
        self.blind=cfg.get("blind",False)
        self.parent=cfg.get("parent",False)
        self.original=21 if self.cat else 18
        self.enrich=cfg.get("enrich",False)
        self.feel=cfg.get("feel",False)
        extra=(31 if self.enrich else 15) if self.track else (57 if self.enrich else 3)
        n=self.original+(0 if self.parent else extra+int(self.feel)*8)
        self.local=cfg.get("local",False)
        if self.local:
            assert self.task=="walk" and not self.parent and not self.blind
            n+=19
        self.timing=cfg.get("timing",False)
        if self.timing:
            assert self.task=="walk" and not self.parent
            n+=44
        self.height_pose=cfg.get("height_pose",False)
        if self.height_pose:
            assert self.timing and self.local
            n+=19
        self.landing=cfg.get("landing",False)
        if self.landing:
            assert self.task=="walk" and self.timing and not self.blind
            n+=22
        self.reference=cfg.get("height_reference")
        self.height_basis=cfg.get("height_basis")
        if self.height_basis is not None:
            assert self.reference is not None and 0.<self.height_basis<1.
        self.alert=cfg.get("alert",False)
        if self.alert:
            assert not self.track and not self.parent and not self.blind
            n+=8
        self.core_width=n
        self.momentum=bool(cfg.get("momentum"))
        # Two layouts were actually trained. For the early timing-only
        # product map the actor already had 155 inputs when motion was
        # appended. The later landing-aware map starts with motion.
        self.early_map=(self.momentum and self.reference is not None and
                        n==77 and self.height_basis is None and not cfg.get("support"))
        self.motion_start=2*n+1 if self.early_map else n
        if self.momentum:
            assert self.task=="walk" and self.timing and not self.blind
            n+=24
        self.motion_width=self.motion_start+24*int(self.momentum)
        self.support=bool(cfg.get("support"))
        if self.support:
            assert self.task=="walk" and not self.blind and not self.parent
            n+=36
        self.phase=cfg.get("phase",False)
        self.phase_start=n
        if self.phase:
            assert self.timing and not self.blind and not self.early_map
            assert not self.enrich and not self.feel and not self.support
            n+=170
        self.reference_width=self.core_width if self.early_map else n
        if self.reference is not None:
            assert self.track and not self.blind and not self.parent
            assert (self.cat and n==36) or self.timing
            n+=self.reference_width+1
        # A few biped trials receive earlier range alone. The only signal
        # about height remains the original 3.6 m sensor. Prefix widths and
        # reference products stay identical to those of the starting policy.
        self.before_width=n
        self.preview=cfg.get("range_preview",False)
        self.preview_extent=cfg.get("preview_extent",6.4)
        if "preview_extent" in cfg:
            assert self.preview and self.preview_extent in (3.6,6.4,9.2)
        if cfg.get("entry_risk"):
            assert self.task=="walk" and self.preview and not cfg.get("entry_reward")
        if self.preview:
            assert self.task=="walk" and self.timing and not self.blind and not self.parent
            n+=8*18
        self.interval_start=n
        self.spacing=cfg.get("spacing")
        if self.spacing is not None:
            assert type(self.spacing) is bool and self.task=="walk" and self.landing
            assert not self.blind and not self.parent
            # Same size in both arms, even if the signal is absent.
            n+=9*18
        self.balance_readings=bool(cfg.get("balance_readings"))
        if self.balance_readings:
            # Present-centre quantities with the same world and warning
            # indicators already available to the actor.
            assert self.task=="physics" and self.alert and self.core_width==n
            n+=8*8
        if cfg.get("spin_cost"):
            assert self.balance_readings
        self.observation_space=gym.spaces.Box(-np.inf,np.inf,(n,),dtype=np.float32)
        self.link=cfg.get("link",None)
        if self.link is not None:
            assert self.task=="walk" and 0.<=self.link<=1.
        self.action_space=gym.spaces.Box(-1.,1.,(3 if self.link==0 else 6,),dtype=np.float32)
        self.model=None
        self.penalty=cfg.get("hit",4. if self.cat else 50.)
        self.bonus=cfg.get("bonus",4. if self.cat else 50.)
        self.survival=cfg.get("survival",1.)
        self.fall=cfg.get("fall",0.)
        self.tight=cfg.get("tight",0.)
        self.factor=cfg.get("factor",1.)
        self.gain=cfg.get("gain",1.)
        self.elevation=cfg.get("high",False)
        self.level=cfg.get("height","high" if self.elevation else "low")
        self.collect=False
        # Optional ablation of the countdown reading, including all its
        # products. Physics, rewards and the real deadline use self.t.
        self.clock_floor=cfg.get("clock_floor",0.)
        assert 0.<=self.clock_floor<=1. and (self.task=="walk" or self.clock_floor==0.)
        self.order_design=cfg.get("bar_order")
        if self.order_design:
            assert self.track and not self.parent and not self.blind and not cfg.get("range_only")
            assert self.order_design in ("rise","shuffle")
            assert not any(cfg.get(k) for k in ("landings","starts","bars_cm","compact","drill","flat","hold"))
            self.exposure=np.zeros((3,7),np.int64)
        self.tallies=np.zeros(8,np.int64)
        self.tap=None

    def _load(self,x0):
        self.model=m=compile_track(self.cat,self.bars,x0)
        self.data=mj.MjData(m)
        self.gravity=float(m.opt.gravity[2])
        self.coeff=m.geom_friction[:,0].copy()
        self.fid=m.geom("floor").id
        self.ids=np.array([m.geom(k).id for k in (GEOMS if self.cat else WALK_GEOMS)])
        self.feet=self.ids[[4,7] if self.cat else [3,6]]
        self.radii=m.geom_size[self.ids,0]
        self.halves=m.geom_size[self.ids,1]
        self.gates={m.geom(f"gate{i}").id:i for i in range(len(self.bars))}
        self.view=mj.MjData(m)
        assert self.dt==m.opt.timestep*self.skip and self.fid==0 and m.nu==6
        for gid,j in self.gates.items():
            assert m.geom_pos[gid,0]==self.bars[j][0]+x0

    def world(self,w):
        m=self.model
        self.w=int(w)
        level=LEVELS[w]
        m.opt.gravity[2]=self.gravity*(level if w==1 else 1.)
        m.geom_friction[:,0]=self.coeff*(level if w==2 else 1.)
        self.motor=level if w==3 else 1.

    @property
    def x(self):
        return float(self.data.qpos[0]-self.x0)

    @property
    def clean(self):
        return len(self.passed-self.hits)

    def obs(self):
        d=self.data
        vector=np.zeros(self.observation_space.shape,dtype=np.float32)
        o=vector[:self.core_width]
        o[:8]=d.qpos[1:]
        if self.cat:
            o[8:17]=d.qvel
            o[8:10]/=10
            o[10:17]/=20
            o[20]=(self.limit-self.t)/self.limit
        else:
            o[8:17]=d.qvel.clip(-10,10)
            o[17]=max(self.clock_floor,1.-self.t/self.limit)
            o[:18]=(o[:18]-CENTRE)/SCALE
            if self.cfg.get("wide"):
                # Extra room for the velocity and height of a jumping body.
                o[0]=(d.qpos[1]-1.2)/.3
                o[8:11]=d.qvel[:3]/[4.,3.,4.]
                o[11:17]=d.qvel[3:]/10.
        if self.blind or self.parent:
            return o
        reading=None
        if self.track:
            # A forward range/height sensor: piecewise-linear bins in 0.4 m steps.
            # Include a short look behind while the trailing leg is still crossing.
            if self.next<len(self.bars):
                x,h=self.bars[self.next]
                if self.next==self.test_gate and self.cue is not None:
                    h=self.cue
                if self.cfg.get("range_only"):
                    h=.26
                if "constant_cm" in self.cfg:
                    # Assessment changes the reading, independently of any
                    # restriction on the policies that can train in a group.
                    assert not self.train and self.cfg["constant_cm"] in (12,26,40)
                    h=self.cfg["constant_cm"]/100.
                gap=x-self.x
                if self.preview and 3.6<=gap<self.preview_extent:
                    # Eight range bins, each multiplying the current 17
                    # proprioceptive measurements and a constant. No clock
                    # or height in this additional block.
                    w=vector[self.before_width:self.interval_start].reshape(8,18)
                    # 3.6 m disables this block while keeping weights and
                    # observations the same size. Standard preview is 6.4 m.
                    width=.8 if self.preview_extent==9.2 else .4
                    z=min(6.999999,(gap-3.6)/width)
                    k=int(z)
                    w[k:k+2,17]=(1.-(z-k),z-k)
                    w[k:k+2,:17]=w[k:k+2,17:]*o[:17]
                if self.spacing and self.next and gap>=3.6:
                    # At complete passage the track can display the spacing
                    # to the next obstacle. It discloses no height. Interpolate
                    # so the same policy accepts fractional live placements.
                    extent=x-self.bars[self.next-1][0]
                    pos=min(8.,max(0.,extent-6.))
                    slot=min(int(pos),7)
                    part=pos-slot
                    block=vector[self.interval_start:].reshape(9,18)
                    block[slot:slot+2,17]=(1.-part,part)
                    block[slot:slot+2,:17]=block[slot:slot+2,17:]*o[None,:17]
                if -1.6<=gap<3.6:
                    reading=h
                    if self.height_basis is not None:
                        # A constant part of the basis, plus the measured
                        # height in its continuous product features below.
                        h=self.height_basis
                    k=(gap+1.6)/.4
                    a=int(k)
                    o[self.original+a]=(1.-(k-a))*self.gain
                    o[self.original+a+1]=(k-a)*self.gain
                    o[self.original+14]=self.gain*h*(2.5 if self.elevation else 8.)
                    if self.enrich:
                        # Interactions between range and measured height.
                        start=self.original+15
                        o[start:start+14]=o[self.original:self.original+14]*((h-.26)/.16)
                        o[start+14]=self.gain*(h-.26)/.16
                        o[start+15]=gap/max(float(d.qvel[0]),1.5)
                    if self.feel:
                        self.view.qpos[:]=d.qpos
                        mj.mj_fwdPosition(self.model,self.view)
                        for k,foot in enumerate(self.feet):
                            centre=self.view.geom_xpos[foot]
                            ax,az=self.view.geom_xmat[foot,2],self.view.geom_xmat[foot,8]
                            rad,half=self.model.geom_size[foot,:2]
                            lead=centre[0]-self.x0+abs(ax)*half+rad
                            low=centre[2]-abs(az)*half-rad
                            idx=self.original+(31 if self.enrich else 15)+k*4
                            o[idx:idx+4]=(lead-self.x,low*2.,x-lead,(low-h)*2.)
                    if self.local:
                        # The additional channels are zero outside the known
                        # obstacle window. The original proprioception remains.
                        i=len(o)-22*int(self.landing)-19*(1+int(self.height_pose))
                        o[i:i+18]=o[:self.original]
                        o[i+18]=1.
                        if self.height_pose:
                            o[i+19:i+38]=o[i:i+19]*((h-.26)/.16)
                    if self.timing:
                        i=self.original+(31 if self.enrich else 15)+8*int(self.feel)
                        self._arrival(o[i:i+44],x,h)
            if self.landing and self.passages:
                prev,tick=self.passages[-1]
                # Partial commands count, even after the public clock saturates.
                dt=self.model.opt.timestep
                age=(round(d.time/dt)-tick)*dt
                if 0.<=age<1.2:
                    fade=min(1.,(1.2-age)/.45)
                    o[-22:-4]=o[:18]*fade
                    o[-4:]=np.asarray([1.,age,self.x-self.bars[prev][0],max(0.,-d.qvel[0])])*fade
        elif self.w:
            readings=getattr(self,"measured",None)
            deviation=LEVELS[self.w]-1. if readings is None else float(readings[self.w-1])
            o[self.original+self.w-1]=self.gain*deviation
            if self.enrich:
                idx=self.original+3+self.original*(self.w-1)
                o[idx:idx+self.original]=o[:self.original]*self.gain
        if self.alert and not self.cfg.get("disabled_warning"):
            # Public upcoming world and warning clock. No information about
            # the effects of the change or about future interactive overrides.
            for step,w in self.plan:
                if step>self.t:
                    left=(step-self.t)*self.dt
                    if left<=2.:
                        o[-8+w]=1.
                        o[-4+w]=1.-left/2.
                    break
        value=self.height_basis if self.height_basis is not None and reading is not None else reading
        if self.balance_readings:
            block=vector[self.core_width:].reshape(8,8)
            self._motion(block[0],None)
            if self.w:
                block[self.w]=block[0]
            block[4:]=o[-8:-4,None]*block[0]
        if self.momentum:
            self._motion(vector[self.motion_start:self.motion_width],value)
        if self.support:
            self._support(vector[self.motion_width:self.reference_width],value)
        if self.phase and reading is not None:
            # Same local inputs as _arrival. A different response to this
            # gait on a short or a long approach is now linear in the products.
            i=self.original+15+4
            begin=self.phase_start
            vector[begin:begin+170]=(o[i:i+10,None]*o[None,:17]).ravel()
        if self.reference is not None and reading is not None:
            # One continuous policy. A measured height multiplies
            # familiar features only during the visible approach.
            relative=(self.reference-reading)/.30
            n=self.reference_width
            vector[n:2*n]=vector[:n]*relative
            vector[2*n]=relative
        return vector

    def _support(self,out,reading):
        """Foot motion and loaded support in a copy of the current state."""
        m,v,d=self.model,self.view,self.data
        v.qpos[:]=d.qpos
        v.qvel[:]=d.qvel
        v.ctrl[:]=d.ctrl
        mj.mj_forward(m,v)
        mj.mj_subtreeVel(m,v)
        weight=m.body_mass.sum()*abs(m.opt.gravity[2])
        force=np.empty(6)
        load=[0.,0.]
        for j in range(v.ncon):
            a,b=v.contact[j].geom
            if a!=0 and b!=0:
                continue
            k=b if a==0 else a
            if k!=self.feet[0] and k!=self.feet[1]:
                continue
            mj.mj_contactForce(m,v,j,force)
            load[int(k==self.feet[1])]+=max(0.,force[0])
        velocity=np.empty(6)
        com=float(v.subtree_com[1,0])
        for i,k in enumerate(self.feet):
            mj.mj_objectVelocity(m,v,mj.mjtObj.mjOBJ_GEOM,k,velocity,0)
            x,_,z=v.geom_xpos[k]
            pitch=float(v.geom_xmat[k,8])
            low=z-m.geom_size[k,0]-abs(pitch)*m.geom_size[k,1]
            out[6*i:6*i+6]=((x-com)/.55,low/.40,velocity[3]/4.,velocity[5]/4.,
                             pitch,min(2.,load[i]/weight))
        if reading is not None:
            out[12:24]=out[:12]
            out[24:36]=out[:12]*((reading-.26)/.16)

    def _motion(self,out,reading):
        """A centre-of-mass and angular-momentum observation in the current pose."""
        v,d,m=self.view,self.data,self.model
        v.qpos[:]=d.qpos
        v.qvel[:]=d.qvel
        mj.mj_kinematics(m,v)
        mj.mj_comPos(m,v)
        mj.mj_comVel(m,v)
        mj.mj_subtreeVel(m,v)
        sx,_,sz=v.subtree_linvel[1]
        cx,_,cz=v.subtree_com[1]
        spin=v.subtree_angmom[1,1]/5.
        out[:8]=((sx-2.5)/1.5,sz/3.,(cz-.88)/.35,(d.qpos[0]-cx)/.25,spin,
                 (d.qvel[0]-sx)/2.,(d.qvel[1]-sz)/2.,abs(spin))
        if reading is not None:
            out[8:16]=out[:8]
            out[16:]=out[:8]*((reading-.26)/.16)

    def _arrival(self,out,x,h):
        """Range expressed in seconds at current COM speed, without future dynamics."""
        m,d,v=self.model,self.data,self.view
        v.qpos[:]=d.qpos
        v.qvel[:]=d.qvel
        mj.mj_kinematics(m,v)
        mj.mj_comPos(m,v)
        mj.mj_comVel(m,v)
        mj.mj_subtreeVel(m,v)
        speed,_,rise=v.subtree_linvel[1]
        gap=x+self.x0-v.subtree_com[1,0]
        eta=gap/max(speed,1.4)
        z=(v.subtree_com[1,2]-.90)/.35
        out[:4]=(eta,(speed-3.)/2.,rise/3.,z)
        weights=out[4:14]
        pos=min(8.999999,max(0.,(eta+.2)/.2))
        i=int(pos)
        weights[i:i+2]=(1.-(pos-i),pos-i)
        out[14:24]=weights*(rise/3.)
        out[24:34]=weights*z
        out[34:44]=weights*((h-.26)/.16)

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        train=options is None
        if train and "constant_cm" in self.cfg:
            raise ValueError("Fixed-reading overrides are for assessment only")
        key=int(self.np_random.integers(10000000,90000000)) if train else options["key"]
        self.test_gate=0 if train else options.get("gate",0)
        height_seed=key
        preset=None
        touch=None
        if train and self.cfg.get("landings") and self.np_random.random()<self.cfg["fraction"]:
            from landing_states import pool
            assert self.task=="walk" and not any(self.cfg.get(k) for k in ("compact","drill","starts","flat"))
            keys,times,ticks,recording,heights=pool(self.cfg["landings"])
            pick=int(self.np_random.integers(len(keys)))
            key=int(keys[pick])
            touch=(int(times[pick]),int(ticks[pick]),recording[pick],float(heights[pick]))
        if train and self.cfg.get("starts") and self.np_random.random()<self.cfg["fraction"]:
            from approach_states import pool
            assert self.task=="walk" and not self.cfg.get("compact") and not self.cfg.get("drill")
            choices,times,recording=pool(self.cfg["starts"])
            pick=int(self.np_random.integers(len(choices)))
            key=int(choices[pick])
            preset=(int(times[pick]),recording[pick])
        self.key=key
        self.bars=()
        self.plan=((0,0),)
        if self.track and not (train and self.cfg.get("flat")):
            height=self.level if train else options.get("height","high" if self.elevation else "low")
            self.bars=course(key,self.seconds,height)
            if train and self.order_design:
                self.bars,self.band_by_bar=order_bars(self.bars,key,self.order_design)
                self.read_bars=set()
            if train and self.cfg.get("compact"):
                # More approaches per sampled decision. Heights never depend on the body.
                gen=np.random.default_rng([220617,key])
                x=float(gen.uniform(3.8,8.8))
                bars=[]
                for _,h in self.bars:
                    bars.append((x,h))
                    x+=float(gen.uniform(6.,10.))
                self.bars=tuple(bars)
            if train and self.cfg.get("drill"):
                gen=np.random.default_rng([3250,key])
                x=float(gen.uniform(1.6,4.9))
                bars=[]
                for _,h in self.bars:
                    if self.cfg.get("shorter"):
                        h=gen.integers(8,31)/100.
                    bars.append((x,h))
                    x+=float(gen.uniform(5.3,9.8))
                self.bars=tuple(bars)
            if train and self.cfg.get("bars_cm"):
                distribution=self.cfg["bars_cm"]
                gen=np.random.default_rng([36690,height_seed])
                # Choose a height independently on each approach. A band
                # mixture can emphasize the extremes without revealing them.
                if self.cfg.get("bands_cm"):
                    bands=self.cfg["bands_cm"]
                    def sample():
                        lo,hi=bands[int(gen.integers(len(bands)))]
                        return int(gen.integers(lo,hi+1))/100.
                    self.bars=tuple((x,sample()) for x,_ in self.bars)
                else:
                    self.bars=tuple((x,int(gen.integers(distribution[0],distribution[1]+1))/100.)
                                    for x,_ in self.bars)
            if touch is not None:
                # The previous barrier stays identical. All subsequent
                # obstacles retain their own sampled heights.
                self.bars=((self.bars[0][0],touch[-1]),*self.bars[1:])
            if not train and options.get("layout"):
                # Public, exhibition-only seven-bar pattern. Build the physical
                # boxes in place. The sensor still sees just the next hurdle.
                layout=options["layout"]
                if len(layout)!=7 or not all(type(h) is int and 5<=h<=55 for h in layout):
                    raise ValueError("Enter seven integer heights from 5 to 55 cm")
                self.bars=tuple((x,layout[j%7]/100.) for j,(x,_) in enumerate(self.bars))
            if not train and "first_x" in options:
                # Standalone placement diagnostic. Move the compiled geometry
                # and the sensor together, even on fractional metre layouts.
                x=float(options["first_x"])
                if not 8.<=x<=12.:
                    raise ValueError("Only the first bar may move inside 8–12 m")
                self.bars=((x,self.bars[0][1]),*self.bars[1:])
            if not train and "second_gap" in options:
                # Move the second and all further physical boxes together.
                # The first box and every subsequent spacing are unchanged.
                interval=options["second_gap"]
                if self.task!="walk" or type(interval) is not int or not 6<=interval<=14:
                    raise ValueError("Use a biped and an integer spacing from 6 through 14 m")
                dx=self.bars[0][0]+interval-self.bars[1][0]
                self.bars=(self.bars[0],*((x+dx,h) for x,h in self.bars[1:]))
            if not train and "first" in options:
                # "first" is the requested test height. Early versions always
                # used the first bar. An optional zero-based gate selects a later one.
                i=self.test_gate
                if type(i) is not int or not 0<=i<len(self.bars):
                    raise ValueError("No such obstacle")
                self.bars=(*self.bars[:i],(self.bars[i][0],float(options["first"])),*self.bars[i+1:])
        if not self.track:
            self.plan=changes(self.cfg,key,self.limit) if train else worlds(options["event"],self.limit)
            if not train and "move_steps" in options:
                self.plan=shifted(options["event"],self.limit,options["move_steps"])
        self.schedule=dict(self.plan)
        physical_seed=(create("Hurdles",key,seconds=self.seconds).seed if self.cat else
                       reset_key("walker2d",key))
        rng=np.random.default_rng(physical_seed)
        eps=.1 if self.cat else .005
        qnoise=rng.uniform(-eps,eps,9)
        if self.bars or self.model is None:
            self._load(float(qnoise[0]))
        self.cue=None if train else options.get("cue")
        if not train and options.get("ghost",False):
            gate=self.model.geom(f"gate{self.test_gate}").id
            self.model.geom_conaffinity[gate]=self.model.geom_contype[gate]=0
        self.world(self.schedule[0])
        m,d=self.model,self.data
        mj.mj_resetData(m,d)
        d.qpos[:]=m.qpos0+qnoise
        d.qvel[:]=.1*rng.standard_normal(9) if self.cat else rng.uniform(-eps,eps,9)
        mj.mj_forward(m,d)
        self.x0=float(d.qpos[0])
        self.fallen=False
        self.train=train
        self.best_x=-1.
        self.furthest_after=-1.
        self.entries=set()
        self.highest=np.zeros((len(self.bars),3))
        self.peak_gap=np.zeros(len(self.bars))
        self.after=[]
        self.t=self.next=0
        self.hits=set()
        self.passed=set()
        self.contacts=[]
        self.passages=[]
        self.impacts={}
        if preset is not None:
            from approach_states import put
            put(self,*preset)
        if touch is not None:
            from landing_states import put
            put(self,*touch[:3])
        return self.obs(),{}

    def _score(self,d,at):
        # Every capsule AND its end caps must be beyond the back edge.
        if self.next<len(self.bars) and self.x>self.bars[self.next][0]:
            i=self.ids
            edge=float(np.min(d.geom_xpos[i,0]-abs(d.geom_xmat[i,2])*self.halves-self.radii))-self.x0
            if edge>self.bars[self.next][0]+.055:
                self.passed.add(self.next)
                self.passages.append((self.next,at))
                self.next+=1

    def _contacts(self,at):
        d=self.data
        for j in range(d.ncon):
            c=d.contact[j]
            a,b=map(int,c.geom)
            idx=self.gates.get(a,self.gates.get(b))
            if idx is None:
                continue
            if idx not in self.hits:
                self.hits.add(idx)
                self.contacts.append((idx,at))
            if self.collect:
                force=np.empty(6)
                mj.mj_contactForce(self.model,d,j,force)
                self.impacts[idx]=max(self.impacts.get(idx,0.),float(force[0]))

    def _move(self):
        m,d=self.model,self.data
        if self.bars and self.train and (self.cfg.get("compact") or self.cfg.get("fast_away")) and self.tap is None:
            # Repeated native steps far from collision, retaining the same
            # solver and exact substep checks around each obstacle.
            x=self.x
            if (self.next==len(self.bars) or x<self.bars[self.next][0]-3.) and (
                    self.next==0 or x>self.bars[self.next-1][0]+3.):
                mj.mj_step(m,d,nstep=self.skip)
                return
        if not self.bars and self.tap is None:
            mj.mj_step(m,d,nstep=self.skip)
            return
        t=self.t*self.skip
        for i in range(self.skip):
            mj.mj_step(m,d)
            if self.bars:
                if d.ncon:
                    self._contacts(t+i)
                # Euler exposes the beginning of the interval. RK4 contacts
                # belong to its solver stages. Use exact poses for the score.
                if self.cat:
                    self._score(d,t+i)
                elif self.next<len(self.bars) and self.x>self.bars[self.next][0]:
                    self.view.qpos[:]=d.qpos
                    mj.mj_fwdPosition(m,self.view)
                    self._score(self.view,t+i+1)
            if self.tap is not None:
                self.tap(self,t+i+1)
                if getattr(self,"stop_at_tap",False) and self.stop:
                    return
        if self.cat and self.t==self.limit-1:
            self.view.qpos[:]=d.qpos
            mj.mj_fwdPosition(m,self.view)
            self._score(self.view,t+self.skip)

    def lift_reward(self,j,x):
        """Pay at most once per forward metre, only before a hit.

        Use the lower end of the lowest capsule. A runner cannot collect
        this reward by jumping in place, looping or balancing on a box.
        """
        advance=max(0.,self.x-max(self.best_x,x))
        self.best_x=max(self.x,self.best_x)
        if not advance or j>=len(self.bars) or j in self.hits:
            return 0.
        target,height=self.bars[j]
        gap=target-self.x
        if not -1.1<gap<2.2:
            return 0.
        d=self.data
        self.view.qpos[:]=d.qpos
        mj.mj_fwdPosition(self.model,self.view)
        i=self.ids
        lowest=float(np.min(self.view.geom_xpos[i,2]-abs(self.view.geom_xmat[i,8])*self.halves-self.radii))
        top=float(self.view.geom_xpos[self.ids[0],2])
        centre=.58 if self.cat else 1.22
        post=min(1.,max(0.,(top-centre)/(height+.12)))
        air=min(1.,max(0.,lowest)/(height+.05))
        upward=min(1.,max(0.,d.qvel[1])/2.5)
        approach=max(0.,1.-abs(gap-1.3)/.9)
        over=max(0.,1.-abs(gap-.10)/1.45)
        if self.cfg.get("feet_over"):
            # Two monotone foot-clearance scores. Progress is measured by the
            # closest and furthest endcaps, relative to the front face of
            # the obstacle. Feet earn full credit only above the bar.
            old=self.highest[j]
            heights=[]
            reward=0.
            zgoal=height+self.cfg.get("extra_cm",8)/100.
            for k,foot in enumerate(self.feet):
                v=self.view
                centre=v.geom_xpos[foot]
                rad,half=self.model.geom_size[foot,:2]
                low=centre[2]-abs(v.geom_xmat[foot,8])*half-rad
                edge=centre[0]-self.x0-target
                dx=abs(v.geom_xmat[foot,2])*half+rad+.055
                leading=edge+dx
                behind=edge-dx
                height_ok=min(1.,max(0.,low)/zgoal)
                heights.append(low)
                draw=max(0.,min(1.,1.+leading/.90))
                through=max(0.,min(1.,1.+behind/(2*dx)))
                score=height_ok*(.64*draw+.36*through)
                if score>old[k]:
                    reward+=.5*self.cfg["lift"]*(score-old[k])
                    old[k]=score
            # One additional approach reward. Credit the lowest foot in
            # flight and the rise of the mass of the whole body.
            rise=max(0.,min(1.,(self.view.subtree_com[1,2]-.58)/zgoal))
            feet=max(0.,min(1.,min(heights)/zgoal))
            lift=(.55*feet+.45*rise)*max(0.,1.-abs(gap-.05)/1.55)
            if lift>old[2]:
                reward+=self.cfg["launch"]*(lift-old[2])
                old[2]=lift
            return reward
        if self.cfg.get("power"):
            # Early feedback for actually leaving the floor with *both* feet.
            # The centre of mass cannot rise just by tucking up the knees.
            z=float(self.view.subtree_com[1,2])
            floor=max(0.,lowest)
            up=height+self.cfg.get("power_margin",.12)
            before=max(0.,1.-abs(gap-self.cfg.get("rise_at",.65))/1.45)
            near=max(0.,1.-abs(gap-self.cfg.get("over_at",0.))/1.10)
            a,b,c=self.highest[j]
            reach=max(a,min(1.25,floor/up)*before)
            across=max(b,min(1.,floor/up)*near)
            height_gain=max(c,max(0.,min(1.,(z-.58)/.50))*before)
            self.highest[j]=reach,across,height_gain
            bonus=(.75*(reach-a)+.25*(height_gain-c))*self.cfg["launch"]
            return bonus+(across-b)*self.cfg["lift"]
        if self.cfg.get("takeoff"):
            # Forward-distance integration, resolved separately at each foot.
            # Reward upward momentum before the bar and progressively higher
            # foot clearance near it. Never pay on a collision or backward step.
            clearance=0.
            for foot in self.feet:
                pos=self.view.geom_xpos[foot]
                ax=self.view.geom_xmat[foot,8]
                rad,half=self.model.geom_size[foot,:2]
                low=pos[2]-abs(ax)*half-rad
                adjusted=target-pos[0]+self.x0
                weight=max(0.,1.-abs(adjusted-.25)/1.05)
                clearance+=.5*weight*max(0.,min(1.,low/(height+.10)))
            early=max(0.,1.-abs(gap-(1.8 if self.cat else 1.15))/.95)
            high=max(0.,1.-abs(gap-.25)/1.55)
            drive=min(1.,max(0.,d.qvel[1]/3.6))
            return advance*(self.cfg["launch"]*early*drive+
                            self.cfg["lift"]*(clearance+.45*high*(post+air)))
        if self.cfg.get("precision"):
            # Three bounded achievements for each approach. A runner gets the
            # incremental improvement at each landmark, even before its first
            # successful clearance. Score the lowest point, not the highest foot.
            peak,foot,body=self.highest[j]
            rising=min(1.,max(0.,float(d.qvel[1]))/3.5)
            reach=max(0.,1.-abs(gap-(1.55 if self.cat else 1.10))/1.1)
            rise=max(peak,rising*reach)
            space=max(0.,1.-abs(gap-.05)/1.25)
            want=height+.10
            height_score=max(0.,1.-abs(lowest-want)/want)
            up=max(foot,height_score*space)
            post_score=max(0.,1.-abs(top-centre-want)/want)
            head=max(body,post_score*space)
            self.highest[j]=rise,up,head
            return self.cfg["launch"]*(rise-peak)+self.cfg["lift"]*(.65*(up-foot)+.35*(head-body))
        return advance*(self.cfg.get("launch",0.)*upward*approach+
                        self.cfg.get("lift",0.)*over*(.35*post+.65*air))

    def economy(self,j):
        """A second, optional goal: clear efficiently, avoiding excess height.

        Award only on clean whole-body passage. This is a task reward,
        not a motor rule, a trajectory target or the independent jump judge.
        """
        if j>=len(self.bars) or j in self.hits:
            return 0.
        pos,h=self.bars[j]
        if abs(self.x-pos)<=1.:
            v=self.view
            v.qpos[:]=self.data.qpos
            mj.mj_fwdPosition(self.model,v)
            z=np.min(v.geom_xpos[self.ids,2]-abs(v.geom_xmat[self.ids,8])*self.halves-self.radii)
            self.peak_gap[j]=max(self.peak_gap[j],float(z))
        if self.next==j:
            return 0.
        miss=(self.peak_gap[j]-h-self.cfg.get("margin",.15))/self.cfg.get("tolerance",.105)
        return self.cfg["economy"]*math.exp(-.5*miss*miss)

    def flight_credit(self,j,x):
        """Reward *sustained* flight in newly covered distance, also on the flat."""
        advance=max(0.,self.x-max(x,self.best_x))
        self.best_x=max(self.x,self.best_x)
        if not advance:
            return 0.
        background=self.cfg.get("between",.2)
        h=.34
        weight=background
        if j<len(self.bars) and j not in self.hits:
            pos,h=self.bars[j]
            dist=abs(pos-self.x)
            weight=max(weight,1.-max(0.,dist-.70)/1.40)
        if weight<=0:
            return 0.
        self.view.qpos[:]=self.data.qpos
        mj.mj_fwdPosition(self.model,self.view)
        v=self.view
        low=float(np.min(v.geom_xpos[self.ids,2]-abs(v.geom_xmat[self.ids,8])*self.halves-self.radii))
        up=max(.32,h+.12)
        z=float(v.subtree_com[1,2])
        air=max(0.,min(low/up,1.2))
        mass=max(0.,min((z-.58)/up,1.2))
        return advance/self.dt*self.cfg["flight"]*weight*(.65*air*air+.35*mass)

    def clearance_reward(self,j,x):
        """Value sustained clearance through the bar, and a controlled approach."""
        advance=max(0.,self.x-max(x,self.best_x))
        self.best_x=max(self.x,self.best_x)
        if not advance or j>=len(self.bars) or j in self.hits:
            return 0.
        where,h=self.bars[j]
        gap=where-self.x
        if not (-1.2<gap<2.0):
            return 0.
        v=self.view
        v.qpos[:]=self.data.qpos
        mj.mj_fwdPosition(self.model,v)
        low=max(0.,float(np.min(v.geom_xpos[self.ids,2]-abs(v.geom_xmat[self.ids,8])*self.halves-self.radii)))
        goal=h+self.cfg.get("margin",.13)
        # The current torso reference need not be directly above both feet.
        # Allocate most credit where the trailing endcaps will actually pass.
        at=math.exp(-.5*((gap+.14)/.36)**2)
        reach=min(1.,low/goal)
        excess=max(0.,low-goal)
        exact=math.exp(-.5*(excess/.095)**2)
        if self.cfg.get("max_excess"):
            # Keep a measurable cost for excessive height even on low bars.
            exact=max(0.,1.-excess/self.cfg["max_excess"])
        target=(reach**2)*((1.-self.cfg["precision_weight"])+self.cfg["precision_weight"]*exact)
        # A hop that is already coming down well ahead of the bar earns
        # little ascent credit. No action, leg or take-off time is imposed.
        up=math.exp(-.5*((gap-.53)/.34)**2)*min(1.,max(0.,float(self.data.qvel[1])/3.))
        cost=self.cfg.get("excess_cost",0.)*at*min(.38,excess)
        extra=0.
        if self.cfg.get("air_balance"):
            # Angular momentum about the body's centre of mass stays almost
            # constant in free flight. Inspect it in the measured pose only.
            v.qvel[:]=self.data.qvel
            mj.mj_comVel(self.model,v)
            mj.mj_subtreeVel(self.model,v)
            rot=(v.subtree_angmom[1,1]-self.cfg.get("rotation",0.))/self.cfg.get("spread",2.1)
            speed=max(0.,min(1.,v.subtree_linvel[1,0]/3.2))
            extra=self.cfg["air_balance"]*at*target*math.exp(-.5*rot*rot)*speed
        return advance*(self.cfg["through"]*at*target+self.cfg["ascent"]*up-cost+extra)

    def close_cost(self,j):
        """Charge for taking a foot too close, until first contact or clearance."""
        if j>=len(self.bars) or j in self.hits:
            return 0.
        x,h=self.bars[j]
        if abs(x-self.x)>1.8:
            return 0.
        m,v=self.model,self.view
        v.qpos[:]=self.data.qpos
        mj.mj_fwdPosition(m,v)
        penalty=0.
        for f in self.feet:
            r,b=m.geom_size[f,:2]
            edge=v.geom_xpos[f,0]-self.x0-x
            low=v.geom_xpos[f,2]-r-b*abs(v.geom_xmat[f,8])
            half_x=r+b*abs(v.geom_xmat[f,2])
            penalty+=foot_risk(edge,low,half_x,h,self.cfg["room"])
        return self.cfg["proximity"]*penalty

    def entry_reward(self,j,x):
        """A bounded training term on entry to the height window.

        Use the actual torso velocity at the first control boundary across
        the line. Crossing twice, going backwards and stalling earn nothing.
        """
        if j>=len(self.bars) or j in self.entries:
            return 0.
        mark=self.bars[j][0]-3.6
        if not x<=mark<self.x:
            return 0.
        self.entries.add(j)
        v=self.data.qvel
        if self.cfg.get("entry_risk"):
            # A learned runner often failed near this vertical speed.
            # Penalize it once during practice. Never alter a torque.
            return -self.cfg["entry_risk"]*math.exp(-.5*((float(v[1])+1.)/.48)**2)
        shape=math.exp(-.5*((v[1]-1.20)/1.05)**2)
        pace=min(1.,max(0.,float(v[0])/3.0))
        return self.cfg["entry_reward"]*shape*pace

    def vertical_cost(self,j):
        """Cost of excess upward kinetic energy per unit weight before the bar."""
        if j>=len(self.bars) or j in self.hits:
            return 0.
        edge,h=self.bars[j]
        if not 0.<=edge-self.x<=1.6:
            return 0.
        m,d,v=self.model,self.data,self.view
        v.qpos[:]=d.qpos
        v.qvel[:]=d.qvel
        mj.mj_kinematics(m,v)
        mj.mj_comPos(m,v)
        mj.mj_comVel(m,v)
        mj.mj_subtreeVel(m,v)
        energy=max(float(v.subtree_linvel[1,2]),0.)**2/(2.*abs(m.opt.gravity[2]))
        excess=max(0.,energy-h-self.cfg.get("reserve",.04))
        return self.cfg["energy"]*min(excess,.50)

    def step(self,u):
        d=self.data
        if self.link is None:
            d.ctrl[:]=u
        elif self.link==0:
            d.ctrl[:3]=d.ctrl[3:]=u
        else:
            d.ctrl[:3]=np.clip(u[:3]+self.link*u[3:],-1,1)
            d.ctrl[3:]=np.clip(u[:3]-self.link*u[3:],-1,1)
        # Actuation, not a visual indicator. The left thigh, shin and ankle
        # receive 35% of their commanded drive throughout the impairment.
        if self.w==3:
            d.ctrl[3:]*=self.motor
        x=self.x
        j=self.next
        hits=len(self.hits)
        clean=self.clean
        if self.train and self.order_design:
            if self.t==0:
                self.exposure[0]+=1
            if j<len(self.bars) and -1.6<=self.bars[j][0]-x<3.6:
                band=self.band_by_bar[j]
                self.exposure[2,band]+=1
                if j not in self.read_bars:
                    self.read_bars.add(j)
                    self.exposure[1,band]+=1
        if self.train and self.cfg.get("tallies"):
            self.tallies[self.w]+=1
        self._move()
        self.t+=1
        r=self.x-x
        if not self.cat:
            self.fallen=not (.8<d.qpos[1]<2. and -1.<d.qpos[2]<1.)
            r=r/self.dt+self.survival*float(not self.fallen)-.001*float(u@u)-self.fall*int(self.fallen)
        elif self.tight:
            r-=self.tight*(1.-math.cos(d.qpos[2]))
        if self.bars:
            r+=self.bonus*(self.clean-clean)-self.penalty*(len(self.hits)-hits)
        if self.cfg.get("through"):
            r+=self.clearance_reward(j,x)
            if self.cfg.get("economy"):
                r+=self.economy(j)
        elif self.cfg.get("flight"):
            r+=self.flight_credit(j,x)
        elif self.elevation:
            r+=self.lift_reward(j,x)
            if self.cfg.get("economy"):
                r+=self.economy(j)
        if self.cfg.get("entry_reward") or self.cfg.get("entry_risk"):
            r+=self.entry_reward(j,x)
        if self.cfg.get("energy"):
            r-=self.vertical_cost(j)
        if self.cfg.get("proximity"):
            r-=self.close_cost(j)
        if self.cfg.get("beyond"):
            # Credit survival after the *entire* runner has passed. The
            # independent evaluator additionally requires a real foot landing.
            if self.next>j and j not in self.hits:
                self.after.append((j,self.t+round(.28/self.dt)))
            if self.after and self.t>=self.after[0][1]:
                n,_=self.after.pop(0)
                if n not in self.hits and not self.fallen and self.x>=self.bars[n][0]+.5:
                    r+=self.cfg["beyond"]
        if self.cfg.get("restart_stride") and j>0 and (j-1) in self.passed and (j-1) not in self.hits:
            # Value the first few metres of sustained motion *after* the pass.
            edge=self.bars[j-1][0]
            start=max(x,self.furthest_after,edge+.55)
            self.furthest_after=max(self.furthest_after,self.x)
            r+=self.cfg["restart_stride"]*max(0.,min(self.x,edge+3.)-start)
        if self.cfg.get("balance") and self.passages:
            _,tick=self.passages[-1]
            age=(self.t*self.skip-tick)*self.model.opt.timestep
            if 0.<=age<1.2:
                # Keep backward and rotational losses bounded. An unstable
                # final instant must not dominate repeated stable landings.
                wobble=d.qpos[2]**2+.035*d.qvel[2]**2+.45*max(.6-d.qvel[0],0.)**2
                r-=self.cfg["balance"]*min(2.,wobble)
        if self.cfg.get("pace"):
            # A smooth bounded incentive to carry the whole body forwards.
            # Use a copy so no dynamics or previous contact is overwritten.
            m,v=self.model,self.view
            v.qpos[:]=d.qpos
            v.qvel[:]=d.qvel
            mj.mj_kinematics(m,v)
            mj.mj_comPos(m,v)
            mj.mj_comVel(m,v)
            mj.mj_subtreeVel(m,v)
            speed=float(v.subtree_linvel[1,0])
            r+=self.cfg["pace"]*math.exp(-.5*((speed-self.cfg["target_speed"])/self.cfg["bandwidth"])**2)
        if self.cfg.get("upright"):
            r-=self.cfg["upright"]*(d.qpos[2]**2+.25*(d.qpos[1]-1.25)**2)
        if self.cfg.get("calm"):
            r-=self.cfg["calm"]*(d.qvel[1]**2+.14*d.qvel[2]**2)
        # Optional practice ends early on a collision, so policies see
        # more approaches. Evaluation always runs to the real stop rule.
        stop=self.train and ((self.cfg.get('restart',False) and len(self.hits)>hits) or
                             (self.cfg.get("tilt_stop",False) and abs(d.qpos[2])>1.35))
        if self.train and self.cfg.get("one_gate") and self.bars:
            # Practice one approach and its immediate landing. Also reset
            # stalled approaches. All competitive races keep all seven bars.
            stop=stop or (self.passages and (self.t*self.skip-self.passages[0][1])*
                           self.model.opt.timestep>=self.cfg["one_gate"]) or self.t>=1300
            stop=bool(stop)
        if self.t in self.schedule:
            self.world(self.schedule[self.t])
        done=self.fallen or stop or self.t>=self.limit
        if (self.t==self.limit and self.bars and self.clean==len(self.bars)
                and not self.fallen and not stop and self.cfg.get("finish_bonus")):
            r+=self.cfg["finish_bonus"]
        if done and self.train and self.cfg.get("tallies"):
            self.tallies[4:]+=(1,int(self.fallen),len(self.hits),self.clean)
        observed=self.obs()
        if self.cfg.get("spin_cost"):
            # The current whole-body angular momentum about its centre,
            # sampled after advancing. No forecast of the next change.
            spin=5.*float(observed[self.core_width+4])
            r-=self.cfg["spin_cost"]*min(4.,(spin/4.)**2)
        return observed,r*self.factor,done,False,{}

