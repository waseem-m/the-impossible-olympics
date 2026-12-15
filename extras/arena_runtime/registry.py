"""Versioned exhibition catalog. Inference loads only the entrant the user chose."""
from dataclasses import dataclass,replace
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import numpy as np
import torch
from actors import actor,BASE as LIVE
from extra_meet import CLASSROOM,manifest
from practice import sha,command
from lineup import check_roster

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT/"results/arena_runtime"
CHECKS = HERE/"archive.json"
ACADEMY = ROOT/"academy/athletes"
SPLIT = LIVE/"legs/training/256.pt"
STAGES = ("initial","half","final")
MAIN = ("Blitz","Atlas","Jolt","Stride","Spring","Vault","Gauge","Leap","Tempo","Switch",
        "Orbit","Glide","Relay","Flux","Point","Centre","Surge")
PARAMS = tuple(f"{layer}.{k}" for layer in ("mlp_extractor.policy_net.0",
                                            "mlp_extractor.policy_net.2","action_net")
               for k in ("weight","bias"))


@dataclass(frozen=True)
class Entry:
    title:str
    group:str
    age:str
    body:str
    path:Path
    digest:str
    cfg:dict
    mode:str="regular"
    section:str=""

    @property
    def sense(self):
        if self.body=="pool":
            return "Swimmer"
        if self.mode=="academy":
            return "Academy range"
        if self.mode=="shared":
            return "Shared leg"
        if self.mode=="partner":
            return "Frozen right leg"
        if self.cfg.get("alert"):
            return "2 s warning"
        if self.cfg.get("parent"):
            return "Physics" if self.body=="cat" else "Proprioception"
        return "Hurdle sensor"

    @property
    def fingerprint(self):
        h = hashlib.sha256(json.dumps(self.cfg,sort_keys=True).encode())
        for part in (self.mode,self.digest,self.section):
            h.update(part.encode())
        if self.mode=="partner":
            h.update(sha(SPLIT).encode())
        return h.hexdigest()

    def load(self):
        if sha(self.path)!=self.digest:
            raise ValueError("Changed checkpoint for "+self.title)
        if self.mode=="shared":
            from leg_policy import load_pair
            model = load_pair(self.path)
        elif self.mode=="partner":
            from partner_policy import paired
            if sha(SPLIT)!=legacy()[str(SPLIT.relative_to(ROOT))]:
                raise ValueError("Changed frozen partner")
            model = paired(self.path)
        elif self.mode=="academy":
            model = archive_actor(self.path,self.section,self.digest)
        else:
            model = actor(self.path)
        return command(model,self.cfg)


@lru_cache(maxsize=32)
def archive_actor(path,section,digest):
    # Mean weights from the Academy classroom export. Same linear/tanh operations as actors.actor.
    with np.load(path,allow_pickle=False) as z:
        arrays = [z[section+"/"+k] for k in PARAMS]
    for v,expected in zip(arrays,[(64,64),(64,),(64,64),(64,),(6,64),(6,)],strict=True):
        if v.shape!=expected or v.dtype!=np.float32 or not np.isfinite(v).all():
            raise ValueError("Invalid Academy policy")
    parts = [torch.from_numpy(a) for a in arrays]
    def policy(obs):
        x = torch.from_numpy(obs)[None]
        for i in (0,2,4):
            x = torch.nn.functional.linear(x,parts[i],parts[i+1])
            if i<4:
                x = x.tanh()
        return x[0].clamp(-1,1).numpy()
    return policy


@lru_cache(None)
def legacy():
    return json.loads(CHECKS.read_text())


def base(body):
    return dict(task="cat" if body=="cat" else "pool" if body=="pool" else "physics",parent=True)


class Registry:
    def __init__(self,library=None):
        if not check_roster():
            raise ValueError("Missing 20 s roster")
        self.entries = {}
        def add(entry):
            if entry.title in self.entries or not re.fullmatch(r"[A-Za-z0-9 ._+-]{1,46}",entry.title):
                raise ValueError("Duplicate or invalid roster entry "+entry.title)
            self.entries[entry.title] = entry
        def archived(name,group,age,body,path,mode="regular"):
            path = LIVE/path
            add(Entry(name,group,str(age),body,path,legacy()[str(path.relative_to(ROOT))],base(body),mode))
        active = manifest()["runners"]
        for k,r in active.items():
            if k=="walkBase":
                continue
            cfg = r["cfg"]
            body = "walk" if cfg["task"] in ("walk","physics") else cfg["task"]
            name = r["name"]
            add(Entry(name,name,"Current",body,CLASSROOM/r["file"],r["sha256"],cfg))
        assert active["walkBase"]["sha256"]==self.entries["Stride"].digest
        for n,file in (("Blitz","earth101"),("Atlas","Atlas"),("Jolt","Jolt")):
            if n!="Blitz":
                archived(n,n,"Current","cat","roster/"+n+".pt")
            archived(n+" 512",n,"20 s pilot","cat","development20/"+n+"/512.pt")
            archived(n+" Classic",n,"12.8 s pilot","cat","runners/"+file+".pt")
        for i in (0,1):
            archived("Stride "+str(i),"Stride",("Before","2.10M")[i],"walk",f"roster/walker-{i}.pt")
        for label,dir in (("Walker 1","walker1"),("Walker 3","walker3"),("Point","swimRoot"),("Centre","swimCOM")):
            wet = label in ("Centre","Point")
            for k in (range(0,512,256) if wet else range(0,1537,64)):
                archived(f"{label} r{k}",label,f"Round {k}","pool" if wet else "walk",
                         f"development20/{dir}/{k}.pt","regular" if wet else "raw")
        for name,body,path in (("Survival","walk","runners/walker2d"),("Base","walk","evidence/walker_base"),
                ("Mass","pool","runners/swimmer"),("Tip","pool","evidence/swimmer_root")):
            for age in STAGES:
                archived(f"{name} {age}",name,"12.8 s "+age,body,f"{path}/{age}.pt",
                         "regular" if body=="pool" else "raw")
        for name in ("Upright","Alternating"):
            archived(name,name,"Reference","walk",f"reference/{name.lower()}.pt","raw")
        for k in (0,128,256):
            archived(f"Twins r{k}","Twins",f"Round {k}","walk",f"legs/training/{k}.pt","shared")
        choices = json.loads((LIVE/"partner/selection.json").read_text())["choices"]
        for variant in ("1","2"):
            label = "Partner "+variant
            for k in (choices["noise"+variant],256):
                archived(f"{label} r{k}",label,f"Round {k}","walk",f"partner/noise{variant}/{k}.pt","partner")
        folder = ROOT/"sprint80/weights"
        for k,r in json.loads((folder/"index.json").read_text()).items():
            if k in ("gauge","vault"):
                assert self.entries[k.title()].digest==r["sha"]
                continue
            add(Entry(k.title(),k.title(),"80 m study","cat",folder/(k+".pt"),r["sha"],r["cfg"]))
        # The public set can live in another worktree, with private graduates
        # supplied in a second library. Import each explicit folder only once.
        requested = list(library) if isinstance(library,(list,tuple)) else [library]
        if (ACADEMY/"manifest.json").is_file():
            requested.insert(0,ACADEMY)
        for path in dict.fromkeys(Path(x).resolve() for x in requested if x):
            self.import_library(path,add)
        self.names = MAIN+tuple(k for k in self.entries if k not in MAIN)
        if set(self.names)!=set(self.entries):
            raise ValueError("Incomplete roster")

    def import_library(self,folder,add):
        """Read an explicit, local, hash-pinned library. No automatic search of experiment folders."""
        data = json.loads((folder/"manifest.json").read_text())
        if data["version"]!="arena-1":
            raise ValueError("Unknown checkpoint manifest")
        originals = dict(self.entries)
        for r in data["entries"]:
            file = (folder/r["file"]).resolve()
            if folder.resolve() not in file.parents or not file.is_file():
                raise ValueError("File is not in the checkpoint library")
            if not re.fullmatch("[a-f0-9]{64}",r["sha256"]):
                raise ValueError("A SHA-256 digest is required")
            info = dict(title=r["name"],group=r["group"],age=r["age"],path=file,digest=r["sha256"])
            if r["like"]=="academy" and file.suffix==".npz":
                e = Entry(**info,body="walk",mode="academy",cfg=base("walk"),section=r["section"])
            elif (r["like"] in originals and originals[r["like"]].mode!="academy"
                  and file.suffix==".pt"):
                e = replace(originals[r["like"]],**info)
            else:
                raise ValueError("Declare the compatible observation and actor format")
            if not all(re.fullmatch(r"[A-Za-z0-9 ._+-]{1,28}",s) for s in (e.group,e.age)):
                raise ValueError("Invalid group or checkpoint label")
            add(e)

    def compatible(self,pool):
        return tuple(n for n in self.names if (self.entries[n].body=="pool")==pool)

    def __getitem__(self,name):
        if name not in self.entries:
            raise ValueError("Unknown athlete "+name)
        return self.entries[name]
