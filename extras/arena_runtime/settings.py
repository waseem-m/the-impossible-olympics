"""Serializable exhibition rules. Integer milliseconds keep all controller clocks exact."""
from dataclasses import dataclass,replace
import secrets
from running import course,worlds
from meet import LIVE_LENGTHS

PRESETS = ("earth","moon","ice","leg","mix","hurdles","pool")
LABELS = ("Earth Dash","Moon Bounce","Butter Track","Sleepy Leg","The Medley","Hurdles","Freestyle")
HEIGHTS = ("low","middle","high","varied","tower")
DURATIONS = tuple(LIVE_LENGTHS)
BOUNDS = {"gravity":(15,160),"grip":(5,200),"drive":(5,100),
          "density":(40,180),"viscosity":(20,300),"current":(-150,150)}
GROUND = ("gravity","grip","drive")
WATER = ("density","viscosity","current")


def integer(k,v,lo,hi):
    if type(v) is not int or not lo<=v<=hi:
        raise ValueError(f"{k} must be an integer from {lo} to {hi}")
    return v


def random_key():
    # Independent development randomness. Does not load any bank of historical starts.
    return 40000000+secrets.randbelow(50000000)


@dataclass(frozen=True)
class Physics:
    gravity:int=100
    grip:int=100
    drive:int=100
    density:int=100
    viscosity:int=100
    current:int=0

    def __post_init__(self):
        for k,(lo,hi) in BOUNDS.items():
            integer(k,getattr(self,k),lo,hi)

    def valid(self,pool):
        if any(getattr(self,k)!=getattr(DEFAULT,k) for k in (GROUND if pool else WATER)):
            raise ValueError("Incompatible start or change for this body")

    @property
    def world(self):
        # The category for the stadium and one-hot warning. Sensor values keep all simultaneous changes.
        return 3 if self.drive!=100 else 2 if self.grip!=100 else 1 if self.gravity!=100 else 0

    def actual(self):
        return self.gravity/100.,self.grip/100.,self.drive/100.


DEFAULT = Physics()
NIGHT = (DEFAULT,Physics(gravity=25),Physics(grip=5),Physics(drive=35))


@dataclass(frozen=True)
class Ticket:
    event:str="earth"
    names:tuple=("Blitz","Stride","Spring")
    key:int=380001
    seconds:int=20
    physics:Physics=DEFAULT
    level:str="high"
    heights:tuple=()
    first_cm:int=0
    gap_cm:int=0
    barriers:bool=False
    plan:tuple=()

    def __post_init__(self):
        if self.event not in PRESETS or self.level not in HEIGHTS:
            raise ValueError("Unknown track or hurdle band")
        if isinstance(self.names,list):
            object.__setattr__(self,"names",tuple(self.names))
        if type(self.names) is not tuple or not 1<=len(self.names)<=3 or not all(
                type(v) is str and v for v in self.names):
            raise ValueError("Use one to three named athletes")
        integer("race number",self.key,0,99999999)
        if type(self.seconds) is not int or self.seconds not in DURATIONS:
            raise ValueError("Use a 20, 40, 60, 80 or 100 second race")
        if type(self.barriers) is not bool:
            raise ValueError("Expected a track selection")
        if isinstance(self.heights,list):
            object.__setattr__(self,"heights",tuple(self.heights))
        if type(self.heights) is not tuple or len(self.heights) not in (0,7):
            raise ValueError("Choose the seven heights in cm")
        for h in self.heights:
            integer("height",h,5,55)
        integer("first bar",self.first_cm,0,1400)
        integer("spacing",self.gap_cm,0,1400)
        if self.first_cm and self.first_cm<500 or self.gap_cm and self.gap_cm<600:
            raise ValueError("The first bar needs 5 m, subsequent bars 6 m apart")
        if self.pool and self.hurdles or not self.hurdles and (self.heights or self.first_cm or self.gap_cm):
            raise ValueError("A hurdle course is required")
        if isinstance(self.physics,dict):
            object.__setattr__(self,"physics",Physics(**self.physics))
        if not isinstance(self.physics,Physics):
            raise ValueError("Invalid physics")
        self.physics.valid(self.pool)
        timeline = []
        prev = 0
        for t,p in self.plan:
            integer("scheduled time",t,200,self.end-200)
            if t%200 or t<=prev:
                raise ValueError("Use increasing changes at 200 ms boundaries")
            if isinstance(p,dict):
                p = Physics(**p)
            if not isinstance(p,Physics):
                raise ValueError("Invalid scheduled physics")
            p.valid(self.pool)
            prev = t
            timeline.append((t,p))
        object.__setattr__(self,"plan",tuple(timeline))

    @property
    def end(self):
        return self.seconds*1000

    @property
    def pool(self):
        return self.event=="pool"

    @property
    def hurdles(self):
        return self.barriers or self.event=="hurdles"

    def course(self):
        if not self.hurdles:
            return ()
        rows = course(self.key,self.seconds,self.level)
        first = self.first_cm/100. if self.first_cm else rows[0][0]
        bars = []
        for j,(x,h) in enumerate(rows):
            where = first+j*self.gap_cm/100. if self.gap_cm else x+first-rows[0][0]
            height = self.heights[j%7]/100. if self.heights else h
            bars.append((float(where),float(height)))
        return tuple(bars)

    def schedule(self):
        if self.plan:
            return ((0,self.physics),)+self.plan
        if self.event in ("earth","hurdles","pool"):
            return ((0,self.physics),)
        def change(w):
            if not w:
                return self.physics
            field = GROUND[w-1]
            return replace(self.physics,**{field:getattr(NIGHT[w],field)})
        return tuple((k,change(w)) for k,w in worlds(self.event,self.end))

    @property
    def title(self):
        return LABELS[PRESETS.index(self.event)]+(" + bars" if self.barriers and self.event!="hurdles" else "")

    def check(self,registry):
        for n in self.names:
            if (registry[n].body == "pool") != self.pool:
                raise ValueError(f"{n} cannot enter {self.title}")
        return self


def winners(rows):
    if not rows or not any(r["legal"] for r in rows):
        return []
    best = max(r["mm"] for r in rows if r["legal"])
    return [j+1 for j,r in enumerate(rows) if r["legal"] and r["mm"]==best]
