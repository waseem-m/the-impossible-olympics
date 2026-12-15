"""Interactive and offline play of development specialists using one simulation path."""
from dataclasses import asdict,dataclass
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import mujoco as mj

from actors import BASE,actor
from practice import ROOT,OUT,environment,command,sha
from running import EVENTS,WORLDS,worlds
from walk import FootSensor
from measure import body_metrics,spec
from meet import capsules,LIVE_LENGTHS

CARDS=("cat","walk","pool","moon","ice","leg","mix","earth")
TITLES=("CAT HURDLES","BIPED HURDLES","THE FREESTYLE","MOON BOUNCE",
        "BUTTER TRACK","SLEEPY LEG","THE MEDLEY","EARTH DASH")
LEVELS=("high","varied","low","middle","tower")
TERRAIN=("Earth","25% gravity","5% friction","35% left drive")
CLASSROOM=BASE/"specialists"
VERSION="extra-1"


@dataclass(frozen=True)
class Ticket:
    event:str="cat"
    key:int=81001
    seconds:int=20
    height:str="high"
    lab:int=0
    middle_cm:int=26
    bar:int=1
    layout:tuple=()
    first_x:float|None=None

    @property
    def task(self):
        return self.event if self.event in CARDS[:3] else "physics"

    @property
    def bars(self):
        return self.task in ("cat","walk")

    @property
    def name(self):
        return TITLES[CARDS.index(self.event)]

    def __post_init__(self):
        if isinstance(self.layout,list):
            object.__setattr__(self,"layout",tuple(self.layout))
        if not isinstance(self.layout,tuple) or (self.layout and (
                not self.bars or len(self.layout)!=7 or
                not all(type(v) is int and 5<=v<=55 for v in self.layout))):
            raise ValueError("Custom hurdles require seven heights from 5 to 55 cm")
        if self.event not in CARDS or self.seconds not in LIVE_LENGTHS:
            raise ValueError("Invalid event or duration")
        if type(self.key) is not int or not 0<=self.key<=99999999:
            raise ValueError("Use an integer race ID from 0 to 99999999")
        if self.first_x is not None and (not self.bars or type(self.first_x) not in (int,float)
                                       or self.first_x not in tuple(8+i*.5 for i in range(9))):
            raise ValueError("Only hurdle races allow moving the first bar in 0.5 m steps from 8 to 12 m")
        if type(self.bar) is not int or not 1<=self.bar<=7:
            raise ValueError("Choose a hurdle from 1 to 7")
        if type(self.middle_cm) is not int or not 5<=self.middle_cm<=55:
            raise ValueError("Middle-lane reading must be 5 to 55 cm")
        if self.height not in LEVELS or self.lab not in (0,1,2,3) or (self.lab and not self.bars):
            raise ValueError("Invalid track or laboratory mode")

    def options(self,lane):
        args=dict(key=self.key,event=self.event,height=self.height)
        if self.layout:
            args["layout"]=self.layout
        if self.first_x is not None:
            args["first_x"]=self.first_x
        if self.lab:
            h=(.12,self.middle_cm/100.,.40)[lane]
            args.update(first=.40 if self.lab==3 else h,gate=self.bar-1,
                        cue=(.40,self.middle_cm/100.,.12)[lane] if self.lab==2 else h)
        return args


def manifest():
    info=json.loads((CLASSROOM/"roster.json").read_text())
    for row in info["runners"].values():
        if sha(CLASSROOM/row["file"])!=row["sha256"]:
            raise ValueError("Changed policy file "+row["file"])
    return info


def crew(ticket,info):
    slots=info["events"][ticket.event]
    if ticket.lab:
        slots=[info.get("lab",{}).get(ticket.event,slots[-1])]*3
    return [info["runners"][k] for k in slots]


def entrant(name,tag,task,source):
    """Development-only preview, also used to audit an export."""
    path,cfg=spec(task,source)
    return dict(name=name,tag=tag,file=str(path),cfg=cfg,source=source,sha256=sha(path))


def cast_json(value):
    if isinstance(value,np.generic):
        return value.item()
    raise TypeError("Unsupported field type")


def plain(value):
    return json.loads(json.dumps(value,allow_nan=False,default=cast_json))


class Lane:
    """Keep the simulator, history and pose viewer in different memory."""
    def __init__(self,ticket,row,i):
        self.ticket=ticket
        self.row=row
        self.name=row["name"]
        self.tag=row["tag"]
        self.i=i
        self.cfg=cfg=row["cfg"]
        if cfg["task"]!=ticket.task:
            raise ValueError("Athlete on the wrong track")
        source=CLASSROOM/row["file"]
        if sha(source)!=row["sha256"]:
            raise ValueError("Weights do not match the selected roster")
        self.drive=command(actor(source),cfg)
        self.pool=ticket.task=="pool"
        self.cat=ticket.task=="cat"
        self.walk=not (self.pool or self.cat)
        self.e=e=environment(cfg,ticket.seconds)
        self.obs,_=e.reset(options=ticket.options(i))
        self.d=d=e.data
        self.m=m=e.model
        self.mask=tuple((float(a),float(b)) for a,b in getattr(e,"bars",()))
        self.view=mj.MjData(m)
        self.ids=np.arange(1,m.ngeom) if self.pool else e.ids
        self.q=[d.qpos.copy()]
        self.x0=e.x0
        self.dt=m.opt.timestep
        self.trace=[(0.,0.) if self.pool else 0.]
        self.forces=[]
        self.sensor=FootSensor(m) if self.walk else None
        self.changes=[0]
        self.last=0
        self.actions=[]
        self.total=0.
        self.digest=hashlib.sha256()
        self.done=False
        self.detail=None
        self.info=None
        if ticket.lab:
            opts=ticket.options(i)
            self.name=str(round(opts["first"]*100))+" cm"
            self.tag=f'Reads {round(opts["cue"]*100)} cm'
        if self.pool:
            self.xy=[(0.,0.)]
            self.twin=mj.MjData(m)
            self.twin.qpos[:]=d.qpos
            self.twin.qvel[:]=d.qvel
            mj.mj_forward(m,self.twin)
        else:
            e.collect=True
            e.tap=self.remember

    def remember(self,e,t):
        self.q.append(e.data.qpos.copy())

    def sample(self,world):
        d,m,e=self.d,self.m,self.e
        if self.ticket.task=="physics" and world!=e.w:
            e.world(world)
            self.obs=e.obs()
        u=self.drive(self.obs)
        self.actions.append(u)
        self.obs,r,self.done,_,_=e.step(u)
        self.total+=r
        for a in (u,d.ctrl,d.qpos,d.qvel):
            self.digest.update(a.tobytes())
        if self.pool:
            twin=self.twin
            twin.ctrl[:]=u
            for j in range(4):
                mj.mj_step(m,twin)
                self.q.append(twin.qpos.copy())
                self.view.qpos[:]=twin.qpos
                mj.mj_kinematics(m,self.view)
                mj.mj_comPos(m,self.view)
                self.xy.append((self.view.subtree_com[1,0]-e.x0,self.view.subtree_com[1,1]-e.y0))
            assert np.array_equal(twin.qpos,d.qpos) and np.array_equal(twin.qvel,d.qvel)
        if self.walk:
            self.sensor.weight=m.body_mass.sum()*abs(m.opt.gravity[2])
            g,rf,lf,_=self.sensor.read(d)
            self.forces.append((g,rf,lf))
            lead=1 if g>=.1 and rf>=.1 and lf<.1 else -1 if g<=-.1 and lf>=.1 and rf<.1 else 0
            self.changes.append(self.changes[-1]+int(bool(lead and self.last and lead!=self.last)))
            if lead:
                self.last=lead
        self.trace.append((e.x,e.lateral) if self.pool else e.x)
        if not np.isfinite(self.obs).all() or abs(d.time-e.t*e.dt)>1.e-7:
            raise ArithmeticError("Unstable simulator")
        if self.done:
            self.finish()

    def finish(self):
        row,details=body_metrics(self.e,self.q,self.trace,self.forces)
        if self.walk:
            assert row["changes"]==self.changes[-1]
        inputs=np.asarray(self.actions)
        row.update(key=self.ticket.key,event=self.ticket.event,athlete=self.name,source=self.row["source"],sha256=self.row["sha256"],
                   reward=self.total,effort=float((inputs**2).sum(axis=1).mean()),
                   saturation=float((abs(inputs)>=1).mean()),digest=self.digest.hexdigest())
        self.info=plain(row)
        self.detail=plain(details)

    def index(self,time):
        return min(len(self.q)-1,max(0,round(time/self.dt)))

    def pose(self,j):
        self.view.qpos[:]=self.q[j]
        mj.mj_fwdPosition(self.m,self.view)
        return capsules(self.m,self.view,self.ids,[0,1 if self.pool else 2],
                        [self.x0,self.e.y0 if self.pool else 0])

    def metres(self,j):
        return float(self.xy[j][0] if self.pool else self.q[j][0]-self.x0)

    def at(self,time):
        j=self.index(time)
        step=min(self.e.t,int((j*self.dt+1e-9)/self.e.dt))
        hit={i for i,a in getattr(self.e,"contacts",()) if j>a}
        passed={i for i,b in getattr(self.e,"passages",()) if j>=b}
        prev=max(0,j-round(.20/self.dt))
        speed=(self.metres(j)-self.metres(prev))/max(self.dt,(j-prev)*self.dt)
        fell=self.e.fallen and time>=self.e.t*self.e.dt-1.e-9
        p=self.pose(j)
        return Frame(self,j,p,self.metres(j),bool(fell),speed,hit,passed,
                     self.changes[step] if self.walk else 0)

    def close(self):
        self.e.close()


@dataclass
class Frame:
    lane:Lane
    j:int
    pose:np.ndarray
    x:float
    fallen:bool
    speed:float
    hits:set
    passed:set
    changes:int

    @property
    def clean(self):
        return len(self.passed-self.hits)


class Race:
    def __init__(self,ticket,rows=None,commands=()):
        self.ticket=ticket
        self.rows=crew(ticket,manifest()) if rows is None else rows
        if len(self.rows)!=3:
            raise ValueError("Exactly three entrants")
        self.lanes=[Lane(ticket,row,i) for i,row in enumerate(self.rows)]
        for l in self.lanes[1:]:
            np.testing.assert_array_equal(self.lanes[0].d.qpos,l.d.qpos)
            np.testing.assert_array_equal(self.lanes[0].d.qvel,l.d.qvel)
        self.clock=0.
        e=self.lanes[0].e
        self.dt=e.dt
        self.n=e.limit
        self.schedule=dict(getattr(e,"plan",((0,0),)))
        self.inputs=[]
        self.timeline=[]
        self.decisions=0
        self.manual=None
        self.current=0
        self.last=0
        self.pending={}
        for a,w in commands:
            if a in self.pending or type(a) is not int or not 0<=a<self.n or type(w) is not int or w not in range(-1,4) or ticket.task!="physics":
                raise ValueError("Invalid commands")
            self.pending[a]=w

    @property
    def finished(self):
        return self.clock>=self.ticket.seconds

    def switch(self,w):
        if self.ticket.task!="physics" or w not in range(-1,4) or self.decisions==self.n:
            return False
        self.pending[self.decisions]=w
        return True

    def advance(self,t):
        if t<self.clock-1.e-7:
            raise ValueError("Live time must increase. Use at() on the saved trajectory for rewind.")
        self.clock=min(t,self.ticket.seconds)
        # Sample the policy on its original grid. Each requested visual
        # frame comes from the associated solver step, even inside a command.
        count=min(self.n,math.ceil(self.clock/self.dt-1.e-9))
        while self.decisions<count:
            a=self.decisions
            if a in self.schedule:
                self.current=self.schedule[a]
            if a in self.pending:
                z=self.pending.pop(a)
                self.inputs.append([a,z])
                self.manual=z if z>=0 else None
            w=self.current if self.manual is None else self.manual
            if not self.timeline or self.timeline[-1][1]!=w:
                self.timeline.append((a,w))
            for lane in self.lanes:
                if not lane.done:
                    lane.sample(w)
            self.decisions+=1

    def manual_at(self,t):
        """Manual status at the displayed decision, including replay scrubs."""
        a=math.floor(t/self.dt+1.e-7)
        return next((w>=0 for start,w in reversed(self.inputs) if start<=a),False)

    def warning_at(self,t):
        """Exactly the public scheduled event visible to an announced policy."""
        if self.ticket.task!="physics":
            return None
        a=math.floor(t/self.dt+1.e-7)
        for start,w in self.schedule.items():
            if start>a:
                left=(start-a)*self.dt
                if left<=2.:
                    return w,left
                break
        return None

    def attempts(self,focus):
        """Return the first collision or crossing of every attempted bar."""
        if not self.finished or not self.ticket.bars:
            return []
        lane=self.lanes[focus]
        seen=[]
        for b in lane.detail:
            indices=[v for v in (b["cross"],b["hit"]) if v>=0]
            if indices:
                seen.append((min(indices)*lane.dt,b["bar"]))
        return sorted(seen)

    def world_at(self,t):
        a=math.floor(t/self.dt+1.e-7)
        if a==self.decisions and a<self.n and self.manual is None and a in self.schedule:
            return self.schedule[a]
        return next((w for start,w in reversed(self.timeline) if start<=a),0)

    def frames(self,t=None):
        if t is None:
            t=self.clock
        if t<0 or t>self.clock+1e-6:
            raise ValueError("Time outside the simulated interval")
        return [l.at(t) for l in self.lanes]

    def record(self):
        if not self.finished:
            raise RuntimeError("Run through the horn first")
        ticket=asdict(self.ticket)
        if ticket["first_x"] is None:
            ticket.pop("first_x")
        if not ticket["layout"]:
            ticket.pop("layout")
        if ticket["middle_cm"]==26:
            ticket.pop("middle_cm")
        if ticket["bar"]==1:
            ticket.pop("bar")
        return plain(dict(version=VERSION,ticket=ticket,inputs=self.inputs,
                          changes=self.timeline,results=[l.info for l in self.lanes],
                          bars=[l.mask for l in self.lanes],decisions=self.decisions,
                          scores=[l.detail for l in self.lanes]))

    def close(self):
        for l in self.lanes:
            l.close()


def replay(data,rows=None):
    if data.get("version")!=VERSION:
        raise ValueError("Incompatible recording")
    match=Race(Ticket(**data["ticket"]),rows,data["inputs"])
    match.advance(match.ticket.seconds)
    expected=match.record()
    if match.ticket.event=="mix" and all("x17" not in r for r in data["results"]):
        # Compatibility with earlier exhibition records. Their raw post2
        # field was a 12–14 s split on 20 s medleys, never a recovery.
        n=match.n
        b=n*3//5
        for lane,r in zip(match.lanes,expected["results"]):
            r.pop("x17",None)
            at=lambda k:lane.trace[min(k,len(lane.trace)-1)]
            r["post2"]=float(at(b+250)-at(b))
    if expected!=data:
        raise ValueError("Replay data disagree with simulation")
    return match
