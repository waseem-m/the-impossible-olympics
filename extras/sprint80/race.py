"""Independent 80 m cat lane. All times are 10 ms MuJoCo ticks."""
import json
from pathlib import Path
from functools import lru_cache
import numpy as np
from practice import actor, sha, OUT
from measure import sample_bars, judge
from running import Run

HOME = Path(__file__).parent
ROOT = OUT / "s80"
BANK = json.loads((HOME/"weights/index.json").read_text())
FAMILIES = ("26flat","26n","26b","34flat","34n","34b","wide")
D = 3000


def layout(key, family):
    if family == "wide":
        bars = [10,14,20,26,32,38,42]
    else:
        bars = [int(family[:2])+i*{"flat":0,"n":1,"b":2}[family[2:]] for i in range(-3,4)]
    rng = np.random.default_rng([32313,key])
    return list(map(int,rng.permutation(bars)))


def outcome(t, rivals):
    """Shared first counts as a win. None means disqualified, including timeout."""
    if not rivals:
        raise ValueError("empty opposition")
    return sum(t is not None and (u is None or t <= u) for u in rivals)/len(rivals)


def score(arm, result, rivals=()):
    t = result["time"]
    if arm == "win":
        return outcome(t, rivals)
    base = 0 if arm == "sparse" else result["jumps"]/7
    weight = {"safe":0,"middle":1,"fast":4,"sparse":1}[arm]
    return base + (0 if t is None else 1+weight*(1-t/D))


def adjudicate(details, line, fall, cutoff=D):
    count = 0
    for bar in details:
        if not bar["jump"] or (line is not None and bar["passed"] > line):
            break
        count += 1
    if fall is not None and (line is None or fall <= line):
        why = "fall"
    elif any(x["hit"] >= 0 for x in details):
        why = "hit"
    elif line is None or line > cutoff:
        why = "timeout"
    elif count < len(details):
        why = "invalid"
    else:
        why = "legal"
    return dict(time=line if why=="legal" else None, jumps=count, reason=why)


class Lane(Run):
    def __init__(self, name="vault"):
        # Use the standard 20 s reset generator but a separate 600-decision horizon.
        super().__init__(BANK[name]["cfg"].copy(),20)
        self.limit = D//5
        self.trace = np.empty((D+1,9))
        self.tap = self.record

    def _load(self, x0):
        self.bars = tuple((x,h/100) for x,h in zip(self.positions,self.heights))
        super()._load(x0)

    def start(self, key, heights, readings=None, old=False, positions=None, ghost=False):
        self.positions = list(range(10,71,10)) if positions is None else positions
        self.heights = heights
        self.readings = readings
        assert len(heights)==len(self.positions)==7
        self.old = old
        self.line = self.fall = None
        self.stop = 0
        obs,_ = super().reset(options=dict(key=key,ghost=ghost))
        self.trace[0] = self.data.qpos
        return obs

    def obs(self):
        # Override only the indicated height. All derived products use the same value.
        self.test_gate = self.next
        self.cue = (self.readings[self.next]/100 if self.readings is not None
                    and self.next < len(self.bars) else None)
        a = super().obs()
        if self.old:
            a[20] = max(0,1-self.t/400)
        return a

    def record(self, env, tick):
        if self.stop:
            return
        q = self.data.qpos
        self.trace[tick] = q
        if abs(q[2]) >= 1.35:
            self.fall = tick
        if q[0]-self.x0 >= 80:
            self.line = tick
        if self.line or self.fall or self.hits or tick==D:
            self.stop = tick

    def verdict(self):
        q = self.trace[:self.stop+1]
        # Euler passage/solver timestamps refer to the pre-step pose.
        self.contacts = [(j,t) for j,t in self.contacts if t<=self.stop]
        self.passages = [(j,t) for j,t in self.passages if t<=self.stop]
        self.samples = sample_bars(self,q)
        self.detail = judge(self,q,*self.samples)
        return adjudicate(self.detail,self.line,self.fall)


@lru_cache(None)
def runner(name):
    if name in BANK:
        p = HOME/"weights"/(name+".pt")
        assert sha(p)==BANK[name]["sha"]
    else:
        p = ROOT/name
    return actor(p)


def race(name,key,family,reading="true",old=False,**kwargs):
    env = Lane(name if name in BANK else "vault")
    heights = layout(key,family) if isinstance(family,str) else family
    cues = None if reading=="true" else ([int(reading)]*7 if isinstance(reading,(int,str)) else reading)
    obs = env.start(key,heights,cues,old,**kwargs)
    policy = runner(name)
    while not env.stop:
        obs = env.step(policy(obs))[0]
    return env.verdict(),env
