"""Load versioned classroom athletes only. No access to the official evaluation bank."""
import json
from hashlib import sha256
from pathlib import Path
from functools import lru_cache
from actors import BASE, actor

ROSTER=BASE/"roster"


def check_roster(root=ROSTER):
    """Reject incomplete final exports and corrupt weights before opening the display."""
    groups={"cats":("Blitz","Atlas","Jolt"),"walker":tuple(f"walker-{i}.pt" for i in range(3))}
    if not root.exists():
        return False
    for name,expected in groups.items():
        meta=json.loads((root/(name+".json")).read_text(encoding="utf8"))
        ids=meta["hashes"]
        if set(ids)!=set(expected):
            raise ValueError("Incomplete final roster for "+name)
        for key in expected:
            path=root/(key+".pt" if name=="cats" else key)
            if sha256(path.read_bytes()).hexdigest()!=ids[key]:
                raise ValueError("Roster weights do not match "+path.name)
    return True


def has_walk():
    return (ROSTER/"walker.json").exists()


def has_cats():
    return (ROSTER/"cats.json").exists()


@lru_cache(None)
def walk_manifest():
    return json.loads((ROSTER/"walker.json").read_text())


def cat(camp):
    if has_cats():
        return ROSTER/(camp+".pt")
    return BASE/"development20"/camp/"512.pt"


def receive(i,training):
    if not training and i!=2:
        # Keep the two earlier policies frozen, with their own observation units.
        return BASE/"reference"/("upright.pt" if i==0 else "alternating.pt")
    return ROSTER/("walker-"+str(i)+".pt")


def get_walker(i,training):
    from walk import environment, FootSensor
    if not training and i!=2:
        cfg=dict(survival=3. if i==0 else 1.)
        steps=(512 if i==0 else 832)*2048
    else:
        cfg=walk_manifest()["cfg"]
        steps=walk_manifest()["steps"][i]
    env=environment(cfg)
    return env,steps,FootSensor(env.model)


class LeadCounter:
    def __init__(self):
        self.previous=0
        self.changes=0

    def update(self,g,rf,lf):
        lead=1 if g>=.10 and rf>=.10 and lf<.10 else -1 if g<=-.10 and lf>=.10 and rf<.10 else 0
        if lead:
            if self.previous and lead!=self.previous:
                self.changes+=1
            self.previous=lead
