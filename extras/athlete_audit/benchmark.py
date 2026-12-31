"""Register and run matched, read-only inference. Run via extras/run."""
import argparse
from collections import Counter
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import time

import mujoco as mj
import numpy as np
from athlete_audit.handoff import handoff
import torch

from academy.environment import Lesson
from actors import actor
from clinic import sight, visitors
from extra_meet import CLASSROOM
from running import Run
from tier1.common import HERE as TIER, read, sha
from tier1.lane import Lane
from tier1.obstacles import Track, card, ordinary
from tier1.sprint import heat
from walk import CENTRE, SCALE

ROOT = TIER.parents[2]
EXTRAS = TIER.parent
STANDARD = ROOT/"olympic-standards/extras/results/standard"
ARCHIVE = ROOT/"extras/results"
OUTCOMES = ("earth", "moon", "ice", "leg", "to_moon", "to_ice", "to_leg", "moon_ice", "ice_moon")
PANELS = ("ordinary", "height", "spacing", "both")
# Separate namespaces from Tier 1 (<= 69,999,999 or 91,000,000–96,242,879 for Cat practice)
# and the documented older evaluation panels. These are development panels.
DISCOVERY = tuple(range(98418400, 98418412))
CONFIRM = tuple(range(98419600, 98419696))
torch.set_num_threads(1)


def csv_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def put(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def register():
    records, exclusions = [], []

    def include(name, body, path, schema, recipe, source, group, lifetime=None, view=""):
        if not path.is_file():
            exclusions.append([name, "checkpoint unavailable", source])
            return
        if recipe.get("link") is not None or recipe.get("hold", 1) != 1:
            exclusions.append([name, "nonstandard action interface or cadence", source])
            return
        records.append(dict(name=name, body=body, path=str(path.relative_to(ROOT)),
                            checksum=sha(path), schema=schema, recipe=recipe, source=source,
                            group=group, lifetime=lifetime, view=view))

    for name, row in read(CLASSROOM/"roster.json")["runners"].items():
        cfg = row["cfg"]
        if cfg["task"] == "pool":
            exclusions.append([row["name"], "swimmer morphology", row["source"]])
            continue
        body = "cat" if cfg["task"] == "cat" else "biped"
        p = CLASSROOM/row["file"]
        assert sha(p) == row["sha256"]
        include(row["name"], body, p, "legacy", cfg, row["source"], "exhibition")
    for name in ("Atlas","Jolt"):
        p = EXTRAS/"live/runners"/(name+".pt")
        include("Historical "+name, "cat", p, "tier1", {}, name, "legacy-running", 4915200)
    for p in sorted((TIER/"parents").glob("earth-*.pt")):
        include("Cat "+p.stem+" T1", "cat", p, "tier1", {}, p.stem, "tier1-running", 4915200)
    history = {(r["line"], r["block"], r["role"]):r for r in csv_rows(TIER/"evidence/accounting/histories.csv")}
    for p in sorted((TIER/"entrants").glob("*/*.pt")):
        family = p.parent.name
        body = family.split("-")[0]
        block, role = p.stem.split("-",1)
        h = history.get((family,block,role),{})
        if family.endswith("-running"):
            schema, cfg = "tier1", {}
        else:
            schema = "legacy"
            cfg = dict(card("spring" if body=="biped" else "vault")["cfg"])
            if family == "cat-sd1":
                cfg = sd1_recipe()
        include(f"{family} {p.stem}",body,p,schema,cfg,p.stem,"tier1",h.get("lifetime"))
    sd1 = sd1_recipe()
    for role in ("early","late"):
        h = history[("cat-sd1","0",role)]
        known = find_sd1(role)
        if known:
            include("Cat SD1 "+role,"cat",known,"legacy",sd1,role,"tier1-reference",h["lifetime"])

    archive_audit={r["trial"]:r for r in csv_rows(TIER/"evidence/prior_fits.csv")}
    for row in csv_rows(EXTRAS/"results/ledger/cost.csv"):
        task = row["task"]
        source = row["source"]
        if task not in ("cat","walk","physics"):
            exclusions.append([source,"other sport or action interface",task])
            continue
        p = ARCHIVE/(source+".pt")
        receipt = ARCHIVE/row["trial"]/"config.json"
        if not receipt.is_file() or not p.is_file():
            exclusions.append([source,"missing configuration or endpoint",task])
            continue
        audit=archive_audit[row["trial"]]
        assert sha(p) == row["final_sha256"] == audit["final"], source
        assert sha(receipt)==audit["config"], source
        cfg = read(receipt)["cfg"]
        include(source,"cat" if task=="cat" else "biped",p,"legacy",cfg,source,
                "historical-endpoint",int(row["ancestry_decisions"]))
    # Historical deployment aliases and selected earlier/later ages are not
    # necessarily ledger endpoints. Register the direct predecessors of Leap.
    for source in ("horizon/fast/128","horizon/fast/256","allowance/room0/1664","cadence/long/960","cadence/long/1792"):
        p = ARCHIVE/(source+".pt")
        cfg = read(p.parent/"config.json")["cfg"]
        include(source,"biped",p,"legacy",cfg,source,"lineage-checkpoint")

    # Frozen audit catalog. Keep the latest competed age of each run and the
    # previously published best/fixed/final ages for each method and seed.
    published = set(r["actor"] for r in csv_rows(EXTRAS/"standard/evidence/tables/athletes.csv"))
    choices = {}
    for f in sorted((STANDARD/"inventory").glob("*.csv")):
        if f.stem == "rematch":
            continue  # superseded inventory, identical parent run IDs
        for row in csv_rows(f):
            choices.setdefault(row["run"],[]).append(row)
    for run, snapshots in choices.items():
        best_age = max(int(x["decisions"]) for x in snapshots)
        used = set()
        for row in snapshots:
            uid, view = row["actor"], row["view"]
            if uid in used or (uid not in published and int(row["decisions"])!=best_age):
                continue
            used.add(uid)
            recipe = {}
            if view.startswith("spring:"):
                stage = view.split(":")[1]
                recipe = read(ARCHIVE/stage/"config.json")["cfg"]
            elif view.startswith("clinic:"):
                recipe = read(ARCHIVE/"cadence/long/config.json")["cfg"]
            elif view != "academy":
                exclusions.append([run,"composite/unregistered controller",view])
                continue
            include(f"{run}@{row['mark']}","biped",STANDARD/"bank"/(uid+".npz"),
                    "standard",recipe,row["origin"],"standardized",int(row["decisions"]),view)
    return dict(records=records,excluded=exclusions,discovery=DISCOVERY,confirm=CONFIRM)


def sd1_root():
    return TIER/"parents/sd1"


def sd1_recipe():
    return read(sd1_root()/"config.json")["cfg"]


def find_sd1(role):
    return sd1_root()/("0.pt" if role=="early" else "1152.pt")


@lru_cache(maxsize=12)
def packed(path, view):
    with np.load(path, allow_pickle=False) as f:
        values = [torch.from_numpy(f["arr_"+str(i)].copy()) for i in range(6)]
    if view.startswith("clinic:"):
        left, right = [v.contiguous() for v in values[0].split([64,413],dim=1)]
        def act(x):
            x = torch.from_numpy(x)[None]
            x = (torch.nn.functional.linear(x[:,:64].contiguous(),left,values[1]) +
                 torch.nn.functional.linear(x[:,64:].contiguous(),right)).tanh()
            x = torch.nn.functional.linear(x,values[2],values[3]).tanh()
            return torch.nn.functional.linear(x,values[4],values[5])[0].clamp(-1,1).numpy()
        return act

    def act(x):
        x = torch.from_numpy(x)[None]
        for i in range(0,6,2):
            x = torch.nn.functional.linear(x, values[i], values[i+1])
            if i < 4:
                x = x.tanh()
        return x[0].clamp(-1,1).numpy()
    return act


def reader(record, env, clock, *, running, warning=False):
    view, body = record["view"], record["body"]
    if record["schema"] == "raw-biped":
        def sense():
            d = env.data
            n = env.n if running else env.limit
            return np.r_[d.qpos[1:], d.qvel.clip(-10,10), 1-env.t/n].astype("f")
        return sense, None
    if view == "academy":
        s = env if not running else Lesson()
        if running:
            s.data, s.bars, s.static, s.next = env.data, (), False, 0
            s.limit = clock * env.hz
        def sense():
            s.t = env.t
            return s.obs()
        return sense, None
    if record["schema"] == "tier1":
        if running:
            return env.obs, None
        def sense():
            q, v = env.data.qpos, env.data.qvel
            left = 1-env.t/env.limit
            if body == "cat":
                return np.r_[q[1:], v[:2]/10, v[2:]/20, np.zeros(3), left].astype("f")
            native = np.r_[q[1:],v.clip(-10,10),left].astype("f")
            return np.r_[(native-CENTRE)/SCALE,np.zeros(3,dtype="f")]
        return sense, None

    academy_view = None
    if view.startswith("clinic:"):
        academy_view = env if not running else Lesson()
        if running:
            academy_view.data, academy_view.bars = env.data, ()
            academy_view.static, academy_view.next, academy_view.limit = False, 0, clock*env.hz
    cfg = dict(record["recipe"])
    if not warning:
        cfg["disabled_warning"] = True
    s = Run(cfg, clock)
    d, m = env.data, env.model
    s.data,s.model,s.view = d,m,mj.MjData(m)
    s.bars = () if running else tuple(env.bars)
    s.w = s.t = s.next = s.test_gate = 0
    s.train,s.cue = False,None
    s.x0 = float(d.qpos[0]) if running else getattr(env,"x0",0.)
    s.ids=np.array([m.geom(k).id for k in native_geom(body)])
    s.feet=s.ids[[4,7] if body=="cat" else [3,6]]
    s.radii,s.halves=m.geom_size[s.ids,0],m.geom_size[s.ids,1]
    s.fid=m.geom("floor").id
    s.passages,s.passed=[],set()
    s.plan=((0,0),)
    def sense():
        s.t = env.t
        if running:
            s.w = env.w
            if hasattr(env, "gauges") and not cfg.get("categorical", False):
                s.measured = env.gauges[env.w]
        elif body == "cat":
            s.next,s.passages = env.next,env.passages
        z = s.obs()
        if academy_view is not None:
            academy_view.t = env.t
            return sight.combine(academy_view.obs(),z,view.split(":")[1])
        return z
    return sense,s


def native_geom(body):
    from running import GEOMS, WALK_GEOMS
    return GEOMS if body=="cat" else WALK_GEOMS


def geometry_hash(e):
    m=e.model
    arrays=(m.opt.timestep,m.opt.gravity,m.body_mass,m.body_inertia,m.dof_damping,
            m.actuator_gear,m.actuator_ctrlrange,m.actuator_trnid,m.geom_pos,m.geom_size,
            m.geom_friction,m.geom_contype,m.geom_conaffinity,e.data.qpos,e.data.qvel)
    return hashlib.sha256(b"".join(np.asarray(a).tobytes() for a in arrays)).hexdigest()


def run_heat(e, act, r, key, event, clock=20, warning=False, ghost=False):
    setup = {}
    def call(_):
        if not setup:
            sense,s = reader(r,e,clock,running=True,warning=warning)
            setup["sense"] = sense
            setup["fingerprint"] = geometry_hash(e)
            if s is not None and warning:
                setup["sensor"] = s
                setup["sensor"].plan = tuple((int(j),int(e.tape[j])) for j in
                    np.r_[0,np.flatnonzero(np.diff(e.tape))+1])
            elif s is not None:
                setup["sensor"] = s
            if ghost and s is not None:
                s.bars = ((6.,.12),(13.,.22),(20.,.32))
        s = setup.get("sensor")
        if ghost and s is not None and s.next < len(s.bars) and e.x>s.bars[s.next][0]+.75:
            s.passages.append((s.next,e.t*e.skip))
            s.next+=1
        return act(setup["sense"]())
    score=heat(e,call,key,event)
    return {**score,"physics":setup["fingerprint"]}


def hurdle_heat(act, r, key, panel, check=False, *, native=False):
    body=r["body"]
    cfg=card("vault")["cfg"] if body=="cat" else card("spring")["cfg"]
    t=Track(body,cfg)
    t.begin(key,ordinary(body,key,panel))
    e=t.e
    stamp=geometry_hash(e)
    sense,s=reader(r,e,30 if body=="cat" else 12,running=False)
    while not e.stop:
        u=act(sense())
        if body=="cat":
            e.step(u)
        elif s is not None and s.track:
            visitors.move(e,s,u)
        else:
            e.advance(u)
        if native and body=="biped":
            handoff(e, r["view"])
    return {**t.verdict(check),"physics":stamp,"key":key,"event":panel}

def contestant(record):
    p = ROOT/record["path"]
    assert sha(p)==record["checksum"]
    if p.suffix == ".npz":
        assert hashlib.sha256(record["view"].encode()+p.read_bytes()).hexdigest() == p.stem
        return packed(p,record["view"])
    return actor(p)


def score(job):
    index, record, keys, events, courses, variant = job
    begin=time.monotonic()
    act=contestant(record)
    body=record["body"]
    e=Lane(body)
    rows=[]
    try:
        for k in keys:
            for event in events:
                r=run_heat(e,act,record,k,event,**variant)
                rows.append(dict(sport="running",**r))
            for panel in courses:
                r=hurdle_heat(act,record,k,panel,check=k==keys[0] and panel=="ordinary")
                rows.append(dict(sport="hurdles",**r))
    finally:
        e.close()
    return index,dict(rows=rows,seconds=time.monotonic()-begin)


def guarded(job):
    import traceback
    try:
        return score(job)
    except Exception:
        return job[0],dict(error=traceback.format_exc())


def lock(folder):
    data=register()
    # Deduplicate identical actor/interface/observation conventions, preserving labels.
    # Ignore optimization and reward settings only once the sensor configuration
    # is reduced below to fields read by Run.obs and its constructor.
    keys = ("task","parent","blind","wide","enrich","feel","height_pose","local","timing",
            "landing","momentum","support","phase","height_reference","height_basis",
            "gain","high","height","alert","disabled_warning","balance_readings",
            "fixed_reference","range_preview","preview_extent","spacing","link",
            "range_only","constant_cm","clock_floor")
    packed_records = {}
    for record in data["records"]:
        cfg={k:record["recipe"][k] for k in keys if k in record["recipe"]}
        signature=json.dumps([record["checksum"],record["schema"],record["body"],
                              cfg,record["view"]],sort_keys=True)
        if signature not in packed_records:
            record["aliases"]=[]
            packed_records[signature]=record
        else:
            packed_records[signature]["aliases"].append(
                {k: record[k] for k in ("name","group","source","lifetime")})
    data["records"]=list(packed_records.values())
    data["protocol"]=dict(events=OUTCOMES,panels=PANELS,
        exploration_events=("earth","moon_ice"),
        exploration_panels=("ordinary","both"))
    put(folder/"registration.json",data)
    print(len(data["records"]),Counter(x["group"] for x in data["records"]),
          "exclusions",len(data["excluded"]),flush=True)


def run(folder,mode,workers):
    data=read(folder/"registration.json")
    confirmation = read(folder/"confirmation.json") if mode=="confirm" else {}
    if mode=="confirm":
        data["records"] = confirmation["records"]
    out=folder/("confirm" if mode=="anchors" else "screen-corrections" if mode=="repair" else mode)
    out.mkdir(exist_ok=True)
    if mode=="anchors":
        from athlete_audit.report import anchors
        selected=anchors(data["records"],core_only=True)
        put(folder/"anchor-selection.json",dict(entries=sorted(selected),selection="matched Tier 1 core before ranking"))
    jobs=[]
    for i,r in enumerate(data["records"]):
        if mode=="smoke":
            if r["name"] not in ("Leap","Spring","Tempo","Vault","Gauge","biped-running 86201-T1","Cat 101 T1"):
                continue
            keys, events, courses=data["discovery"][:1],("earth","moon_ice"),("ordinary",)
        elif mode in ("screen","repair"):
            if mode=="repair" and not r["view"].startswith("clinic:"):
                continue
            keys=data["discovery"]
            events,courses=data["protocol"]["exploration_events"],data["protocol"]["exploration_panels"]
        elif mode=="confirm":
            if i not in confirmation["entries"]:
                continue
            keys,events,courses=data["confirm"],OUTCOMES,PANELS
        elif mode=="anchors":
            if i not in selected:
                continue
            keys,events,courses=data["confirm"],OUTCOMES,PANELS
        else:
            raise ValueError(mode)
        if not (out/f"{i:04}.json").exists():
            jobs.append((i,r,keys,events,courses,{}))
    print(mode,"jobs",len(jobs),flush=True)
    with ProcessPoolExecutor(workers) as pool:
        done = as_completed(pool.submit(guarded, job) for job in jobs)
        for count, future in enumerate(done, 1):
            i,result=future.result()
            if "error" in result:
                print(i,data["records"][i]["name"],result["error"].splitlines()[-1],flush=True)
            put(out/f"{i:04}.json",result)
            if count%50==0:
                print(count,"/",len(jobs),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("mode",choices=("lock","smoke","screen","repair","anchors","confirm"))
    p.add_argument("--workers",type=int,default=8)
    a=p.parse_args()
    if a.mode=="lock":
        lock(a.directory)
    else:
        run(a.directory,a.mode,a.workers)
