"""Development exhibition. The original 12.8 s reference has its own policy set."""

import hashlib
import json
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from math import ceil
from pathlib import Path
import numpy as np
import mujoco as mj
from actors import BASE, FILES, actor, runner
import lineup
from arena import H, Race
from rules import award
from pilots import STAGES, Trial, reset_key

CUP = ("Qualifier", "Moon Bounce", "Butter Track", "Sleepy Leg", "Medley")
CATS = ("Shuffle", "Crowd control", "Relay", "Hurdles") + CUP
PILOTS = ("Swimmer", "Biped")
PILOT_MODES = PILOTS + ("Legs", "Partner")
MODES = CATS + PILOT_MODES
WORLDS = ("Earth", "Moon", "Butter", "Sleepy")
LEVELS = ((100, 100, 100), (55, 40, 60), (40, 25, 35), (25, 5, 35))
PRESETS = json.loads((BASE / "evidence/stadium27.json").read_text())
TICKS = H * 5
GEOMS = ("torso", "head", "bthigh", "bshin", "bfoot", "fthigh", "fshin", "ffoot")
VERSION = "live-1"
REFERENCE = H / 20
TRAIN_SECONDS = 20
LIVE_LENGTHS = (20, 40, 60, 80, 100)
DURATIONS = (REFERENCE, *LIVE_LENGTHS)
NEW = BASE / "development20"
CAMPS = ("Blitz", "Atlas", "Jolt")


@dataclass(frozen=True)
class Plan:
    mode: str
    key: int
    seed: int
    changes: tuple = ((0, 0, 100),)  # action, world, percent
    obstacles: tuple = ()  # distance from the common starting line, height
    relay: tuple = ()  # action, two lane indices
    variant: bool = False  # original pilot objective
    seconds: float = REFERENCE
    finish_priority: bool = False

    @property
    def decisions(self):
        return round(self.seconds * 20)  # cat controls only

    @property
    def version(self):
        if self.seconds!=REFERENCE and self.mode in CATS and lineup.has_cats():
            return "live-final-cats"
        if self.seconds!=REFERENCE and self.mode=="Biped" and lineup.has_walk():
            return "live-final-walk"
        if self.mode == "Partner":
            return "live-partner-v1"
        if self.mode == "Legs":
            return "live-leg-pair-v1"
        if self.finish_priority:
            return "live-biped-finish-v2"
        return VERSION if self.seconds == REFERENCE else "live-20-v1"

    def record(self):
        data = asdict(self)
        if not self.finish_priority:
            del data["finish_priority"]
        if self.seconds == REFERENCE:
            del data["seconds"]  # retain the exact live-1 schema
        else:
            data["trained_seconds"] = TRAIN_SECONDS
        return data


def create(mode, key=81001, variant=False, seconds=REFERENCE):
    if seconds not in DURATIONS:
        raise ValueError("Unsupported race duration")
    if mode in ("Legs", "Partner") and seconds == REFERENCE:
        raise ValueError("This pilot uses the 20-second roster")
    plan = reference_plan(mode, key, variant)
    if seconds == REFERENCE:
        return plan

    # Keep the seeded course and event sequence. Round to the nearest 50 ms
    # decision, breaking exact half-step ties toward the later boundary.
    n = round(seconds * 20)

    def retime(events):
        return tuple(((t * n + H // 2) // H, *args) for t, *args in events)

    bars = plan.obstacles
    if bars and seconds > TRAIN_SECONDS:
        # Keep the existing first seven hurdles, then extend the seeded course.
        rng = np.random.default_rng([20261214, 30, key])
        bars += tuple((int(rng.integers(10*i-2, 10*i+3)), int(rng.integers(5, 13)) / 100)
                      for i in range(8, 7 * int(seconds // TRAIN_SECONDS) + 1))
    return replace(plan, seconds=int(seconds), finish_priority=mode == "Biped", changes=retime(plan.changes),
                   relay=retime(plan.relay), obstacles=bars)


def reference_plan(mode, key, variant):
    if mode not in MODES or type(key) is not int or not 0 <= key <= 99999999:
        raise ValueError("Unknown race or invalid race number")
    if mode in CUP:
        k = CUP.index(mode)
        info = PRESETS[str(k)]
        seq = [(0, 0, 100)]
        if 1 <= k <= 3:
            seq += [(info["a"], k, LEVELS[3][k - 1]), (info["b"], 0, 100)]
        if k == 4:
            seq += [(64, 1, 25), (128, 2, 5), (192, 0, 100)]
        return Plan(mode, info["seed"], info["seed"], tuple(seq))
    if mode in PILOT_MODES:
        return Plan(
            mode,
            key,
            reset_key("swimmer" if mode == "Swimmer" else "walker2d", key),
            variant=bool(variant),
        )
    # A distinct reset stream, independent of how many draws the script takes.
    seed = int(np.random.SeedSequence([20261214, 28, key]).generate_state(1)[0])
    rng = np.random.default_rng([20261214, 29, key])
    if mode == "Shuffle":
        t = int(rng.integers(35, 65))
        seq = [(0, 0, 100)]
        last = 0
        while t < 205:
            w = int(rng.choice([x for x in (1, 2, 3) if x != last]))
            p = int(rng.integers((25, 5, 25)[w - 1], (61, 41, 61)[w - 1]))
            seq.append((t, w, p))
            last = w
            t += int(rng.integers(30, 57))
            if t < 175 and rng.random() < 0.55:
                seq.append((t, 0, 100))
                last = 0
                t += int(rng.integers(17, 28))
        seq.append((min(t, 232), 0, 100))
        return Plan(mode, key, seed, tuple(seq))
    if mode == "Relay":
        return Plan(mode, key, seed, relay=((80, 1, 2), (160, 1, 2)))
    if mode == "Hurdles":
        boxes = tuple(
            (int(rng.integers(10 * i - 2, 10 * i + 3)), int(rng.integers(5, 13)) / 100.0)
            for i in range(1, 8)
        )
        return Plan(mode, key, seed, obstacles=boxes)
    return Plan(mode, key, seed)


class ObstacleRace(Race):
    """Keep the original 21-input observation. The runners have no range sensor."""

    def __init__(self, plan):
        self.plan = plan
        super().__init__()

    def _initialize_simulation(self):
        # Static collision geometry is compiled in place, including the reset offset.
        x0 = np.random.default_rng(self.plan.seed).uniform(-0.1, 0.1)
        bars = []
        for i, (x, h) in enumerate(self.plan.obstacles):
            bars.append(
                f'<geom name="gate{i}" type="box" pos="{x+x0} 0 {h/2}" '
                f'size=".055 .35 {h/2}" conaffinity="1" contype="1" friction=".4 .1 .1"/>'
            )
        xml = Path(self.fullpath).read_text().replace("</worldbody>", "".join(bars) + "</worldbody>")
        m = mj.MjModel.from_xml_string(xml)
        return m, mj.MjData(m)


def capsules(model, data, ids, axes, offset):
    p = data.geom_xpos[ids][:, axes] - offset
    a = data.geom_xmat[ids][:, np.array(axes) * 3 + 2] * model.geom_size[ids, 1, None]
    return np.stack((p - a, p + a), axis=1)


class Lane:
    def __init__(self, plan):
        self.e = e = ObstacleRace(plan) if plan.obstacles else Race()
        self.decisions = plan.decisions
        self.policies = tuple(policy(i, plan.seconds) for i in range(3))
        e.reset(seed=plan.seed, options={"tape": np.zeros(self.decisions, dtype=int)})
        self.m, self.d = m, d = e.model, e.data
        self.visual = mj.MjData(m)
        self.ids = np.array([m.geom(k).id for k in GEOMS])
        self.floor = m.geom("floor").id
        self.feet = set(self.ids[[4, 7]])
        self.gates = {m.geom(f"gate{i}").id: i for i in range(len(plan.obstacles))}
        self.bars = plan.obstacles
        for geom, idx in self.gates.items():
            assert abs(m.geom_pos[geom, 0] - e.x0 - plan.obstacles[idx][0]) < 1e-12
        self.hits, self.passed = set(), set()
        self.contact_x = []
        self.digest = hashlib.sha256()
        self.u = np.zeros(6, np.float32)
        self.mask = mj.mjtState.mjSTATE_INTEGRATION
        self.vector = np.empty(mj.mj_stateSize(m, self.mask))
        self.fallen = False

    def pose(self):
        # Rendering uses private data. No render call can change live integrator state.
        self.visual.qpos[:] = self.d.qpos
        mj.mj_fwdPosition(self.m, self.visual)
        return capsules(self.m, self.visual, self.ids, [0, 2], [self.e.x0, 0])

    def decide(self, t, world, strength, who):
        e = self.e
        e.t = t
        if world:
            # Match Race.__init__ even at the last bit (0.05 differs from 1 + (0.05 - 1)).
            e.levels[world, world - 1] = 1.0 + (strength / 100 - 1.0)
        e.world(world)
        obs = e.obs()
        # Only the presentation driver extends the clock. Race and the
        # training protocol retain their original 256-decision horizon.
        obs[-1] = (self.decisions - t) / self.decisions
        self.u = self.policies[who](obs)
        self.d.ctrl[:] = self.u * e.mult
        self.digest.update(self.u.tobytes())
        self.digest.update(self.d.ctrl.tobytes())

    def step(self, tick):
        m, d = self.m, self.d
        mj.mj_step(m, d)
        self.contact_x.clear()
        for c in d.contact:
            a, b = map(int, c.geom)
            if a == self.floor and b in self.feet or b == self.floor and a in self.feet:
                self.contact_x.append(float(c.pos[0]) - self.e.x0)
            if self.gates:
                for geom in (a, b):
                    if geom in self.gates:
                        self.hits.add(self.gates[geom])
        if self.gates:
            # mj_step with Euler leaves the start-of-step coordinates in geom_xpos.
            self._passed(d)
            if tick == self.decisions * 5 - 1:
                self.visual.qpos[:] = d.qpos
                mj.mj_fwdPosition(m, self.visual)
                self._passed(self.visual)
        if tick % 5 == 4:
            mj.mj_getState(m, d, self.vector, self.mask)
            if not np.isfinite(self.vector).all() or abs(d.time - (tick + 1) * 0.01) > 1e-8:
                raise RuntimeError("Simulation became unstable")
            self.digest.update(self.vector.tobytes())

    def _passed(self, d):
        i = self.ids
        minimum = (
            np.min(
                d.geom_xpos[i, 0]
                - abs(d.geom_xmat[i, 2]) * self.m.geom_size[i, 1]
                - self.m.geom_size[i, 0]
            )
            - self.e.x0
        )
        for j, (x, h) in enumerate(self.bars):
            if minimum > x + 0.055:
                self.passed.add(j)

    @property
    def x(self):
        return float(self.d.qpos[0] - self.e.x0)

    @property
    def clear(self):
        return len(self.passed - self.hits)

    def close(self):
        self.e.close()


def trial_path(mode, variant):
    if variant:
        return BASE / "evidence" / ("swimmer_root" if mode == "Swimmer" else "walker_base")
    return BASE / "runners" / ("swimmer" if mode == "Swimmer" else "walker2d")


def policy(i, seconds):
    if seconds == REFERENCE:
        return runner(i)
    return actor(lineup.cat(CAMPS[i]))


def body_label(mode, variant):
    if mode == "Biped":
        return "walker1" if variant else "walker3"
    return "swimRoot" if variant else "swimCOM"


@lru_cache(None)
def stages(mode, variant, seconds, finish_priority):
    if mode=="Biped" and seconds!=REFERENCE and lineup.has_walk():
        return tuple(lineup.receive(i,variant) for i in range(3))
    if mode == "Partner":
        from partner_policy import OUT, SOURCE
        choices = json.loads((OUT / "selection.json").read_text())["choices"]
        return (SOURCE, *(OUT / arm / f"{256 if variant else choices[arm]}.pt"
                          for arm in ("noise1", "noise2")))
    if mode == "Legs":
        # Keep both competing policies fixed across the five live durations.
        root = BASE / "legs"
        rounds = json.loads((root / "selection.json").read_text())["rounds"]
        paths = [root / "training" / f"{i}.pt" for i in rounds]
        if not variant:
            paths[0] = NEW / "walker3" / "512.pt"
        return tuple(paths)
    if seconds == REFERENCE:
        return tuple(trial_path(mode, variant) / (s + ".pt") for s in STAGES)
    path = NEW / body_label(mode, variant)
    rounds = (0, 256, 512)
    if mode == "Biped":
        manifest = "finish20.json" if finish_priority else "selection.json"
        rounds = json.loads((path / manifest).read_text())["rounds"]
    return tuple(path / f"{i}.pt" for i in rounds)


class PilotLane:
    def __init__(self, plan, checkpoint):
        name = "swimmer" if plan.mode == "Swimmer" else "walker2d"
        self.show_gait = plan.mode=="Biped" and plan.seconds!=REFERENCE and lineup.has_walk()
        if self.show_gait:
            self.e,self.steps,self.sensor=lineup.get_walker(STAGES.index(checkpoint),plan.variant)
            self.leads=lineup.LeadCounter()
            e=self.e
        else:
            self.e = e = Trial(
                name,
                root_objective=plan.variant and name == "swimmer",
                survival=1.0 if (plan.variant and plan.mode == "Biped") or name=="swimmer" else 3.0,
            )
        weights = stages(plan.mode, plan.variant, plan.seconds, plan.finish_priority)[STAGES.index(checkpoint)]
        self.shared = plan.mode == "Legs" and (plan.variant or checkpoint != STAGES[0])
        if plan.mode == "Partner":
            from partner_policy import paired
            from leg_policy import load_pair
            self.shared = checkpoint == STAGES[0]
            self.policy = load_pair(weights) if self.shared else paired(weights)
        elif self.shared:
            from leg_policy import load_pair
            self.policy = load_pair(weights)
        else:
            self.policy = actor(weights)
        if self.show_gait:
            pass  # step counts include the source run for any continued controller
        elif plan.seconds != REFERENCE:
            self.steps = int(weights.stem) * 2048
        else:
            last = 524288 if e.pool and plan.variant else 1048576
            self.steps = STAGES.index(checkpoint) * (last // 2)
        e.limit = round(plan.seconds / e.dt)
        self.ob, _ = e.reset(seed=plan.seed)
        self.d, self.m = e.data, e.model
        self.visual = mj.MjData(self.m)
        self.ids = np.arange(1, self.m.ngeom)
        self.fallen = False
        self.digest = hashlib.sha256()
        self.contact_x = []

    def step(self, tick):
        if self.fallen:
            return
        u = self.policy(self.ob)
        self.ob, _, _, _, _ = self.e.step(u)
        self.fallen = self.e.fallen
        if self.show_gait:
            g,rf,lf,_=self.sensor.read(self.d)
            self.leads.update(g,rf,lf)
        if not np.isfinite(self.ob).all():
            raise RuntimeError("Non-finite pilot state")
        for a in (u, self.d.qpos, self.d.qvel):
            self.digest.update(a.tobytes())

    def pose(self):
        self.visual.qpos[:] = self.d.qpos
        mj.mj_fwdPosition(self.m, self.visual)
        axes = [0, 1] if self.e.pool else [0, 2]
        return capsules(self.m, self.visual, self.ids, axes,
                        [self.origin_x, self.e.y0 if self.e.pool else 0])

    @property
    def origin_x(self):
        return self.e.com0 if self.e.pool and not self.e.root_objective else self.e.x0

    @property
    def x(self):
        return self.e.x

    def close(self):
        self.e.close()


@lru_cache(None)
def hashes(mode, variant=False, seconds=REFERENCE, finish_priority=False):
    if mode in PILOT_MODES:
        key = "swimmer" if mode == "Swimmer" else "walker2d"
        files = [
            BASE / "models" / (key + ".xml"),
            *stages(mode, variant, seconds, finish_priority),
        ]
        if mode=="Biped" and seconds!=REFERENCE and lineup.has_walk():
            files.append(lineup.ROSTER/"walker.json")
    else:
        files = [
            BASE / "../vendor/gymnasium/envs/mujoco/assets/half_cheetah.xml",
            *([BASE / "runners" / (stem + ".pt") for stem in FILES]
              if seconds == REFERENCE else [lineup.cat(camp) for camp in CAMPS]),
        ]
        if seconds!=REFERENCE and lineup.has_cats():
            files.append(lineup.ROSTER/"cats.json")
    return {str(p.relative_to(BASE)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def valid_command(plan, kind, args):
    if plan.mode in CUP + PILOT_MODES or any(type(x) is not int for x in args):
        return False
    if kind == "swap":
        if plan.mode != "Relay" or tuple(args) not in ((0, 1), (1, 2), (0, 2)):
            return False
    elif kind == "physics":
        if len(args) != 2 or args[0] not in range(4) or not 5 <= args[1] <= 100:
            return False
        if args[0] == 0 and args[1] != 100:
            return False
    elif kind != "release" or args:
        return False
    return True


class Script:
    """Resolve the plan and ordered audience commands without running any physics."""

    def __init__(self, plan):
        self.plan = plan
        self.override = None
        self.scheduled = (0, 100)
        self.automatic = True
        self.drivers = [0, 1, 2]

    def resolve(self, t, commands):
        for a, w, p in self.plan.changes:
            if a == t:
                self.scheduled = w, p
        for kind, *args in commands:
            if kind == "swap":
                self.automatic = False
                i, j = args
                self.drivers[i], self.drivers[j] = self.drivers[j], self.drivers[i]
            else:
                self.override = tuple(args) if kind == "physics" else None
        if self.automatic:
            for a, i, j in self.plan.relay:
                if t == a:
                    self.drivers[i], self.drivers[j] = self.drivers[j], self.drivers[i]
        return [*(self.override or self.scheduled), *self.drivers]


class Heat:
    def __init__(self, plan):
        self.plan = plan
        self.pilot = plan.mode in PILOT_MODES
        self.cup = plan.mode in CUP
        self.interactive = not (self.pilot or self.cup)
        self.lanes = (
            [PilotLane(plan, stage) for stage in STAGES]
            if self.pilot
            else [Lane(plan) for _ in range(3)]
        )
        self.dt = self.lanes[0].e.dt if self.pilot else 0.01
        self.duration = round(plan.seconds / self.dt)
        self.tick = 0
        self.ghosts = [Lane(plan) for _ in range(3)] if plan.mode == "Relay" else []
        self.drivers = [0, 1, 2]
        self.world, self.percent = 0, 100
        self.queue = {}
        self.history = []
        self.actions = []
        self.script = Script(plan)
        self.last_switch = None
        self.last_swap = None
        for lane in self.lanes[1:]:
            np.testing.assert_array_equal(lane.d.qpos, self.lanes[0].d.qpos)
            np.testing.assert_array_equal(lane.d.qvel, self.lanes[0].d.qvel)

    @property
    def finished(self):
        return self.tick == self.duration

    @property
    def all_down(self):
        return self.plan.mode in ("Biped", "Legs", "Partner") and all(lane.fallen for lane in self.lanes)

    @property
    def seconds(self):
        return self.tick * self.dt

    @property
    def distances(self):
        return [lane.x for lane in self.lanes]

    def issue(self, kind, *args):
        if not self.interactive or self.tick >= self.duration - 4:
            return False
        if not valid_command(self.plan, kind, args):
            return False
        t = ceil(self.tick / 5)
        self.queue.setdefault(t, []).append((kind, *args))
        return True

    def _decide(self, t):
        commands = self.queue.pop(t, [])
        self.actions.extend([t, *cmd] for cmd in commands)
        w, p, *drivers = self.script.resolve(t, commands)
        if drivers != self.drivers:
            self.last_swap = (self.seconds, self.drivers, drivers)
        if (w, p) != (self.world, self.percent):
            self.last_switch = self.seconds
        self.world, self.percent, self.drivers = w, p, drivers
        self.history.append([w, p, *drivers])
        for who, lane in zip(drivers, self.lanes):
            lane.decide(t, w, p, who)
        for who, lane in enumerate(self.ghosts):
            lane.decide(t, w, p, who)

    def step(self):
        if self.finished:
            return
        if not self.pilot and self.tick % 5 == 0:
            self._decide(self.tick // 5)
        for lane in self.lanes + self.ghosts:
            lane.step(self.tick)
        self.tick += 1

    def run_to(self, seconds):
        stop = min(self.duration, round(seconds / self.dt))
        if seconds < self.plan.seconds - 1e-10:
            stop = min(stop, self.duration - 1)
        while self.tick < stop:
            self.step()

    def result(self):
        if not self.finished:
            raise ValueError("Heat still running")
        scores = award(self.distances).tolist() if self.cup else None
        return dict(
            format=self.plan.version,
            plan=self.plan.record(),
            inputs=self.actions,
            tape=self.history,
            metres=self.distances,
            points=scores,
            controls_m=[lane.x for lane in self.ghosts],
            hurdles=(
                [
                    dict(hits=sorted(l.hits), passed=sorted(l.passed), clean=l.clear)
                    for l in self.lanes
                ]
                if self.plan.obstacles
                else []
            ),
            fall_s=[l.e.t * l.e.dt if l.fallen else None for l in self.lanes],
            state_action_sha256=[l.digest.hexdigest() for l in self.lanes + self.ghosts],
            files=hashes(self.plan.mode, self.plan.variant, self.plan.seconds, self.plan.finish_priority),
        )

    def close(self):
        for lane in self.lanes + self.ghosts:
            lane.close()


def recorded(result):
    data = result["plan"]
    plan = create(data["mode"], data["key"], data["variant"], data.get("seconds", REFERENCE))
    if plan.finish_priority and result["format"] == "live-20-v1":
        plan = replace(plan, finish_priority=False)
    if (
        result["format"] != plan.version
        or result["files"] != hashes(plan.mode, plan.variant, plan.seconds, plan.finish_priority)
        or json.loads(json.dumps(plan.record())) != json.loads(json.dumps(data))
        or len(result["tape"]) != (0 if plan.mode in PILOT_MODES else plan.decisions)
    ):
        raise ValueError("Race version, inputs or runner files do not match")
    # Rebuild the entire tape from independent inputs before replaying anything.
    # A copied tape alone does not establish that the named commands generated it.
    queue = {}
    last = 0
    if not isinstance(result["inputs"], list) or not isinstance(result["tape"], list):
        raise ValueError("Invalid input or tape format")
    for record in result["inputs"]:
        if not isinstance(record, list) or len(record) < 2:
            raise ValueError("Malformed command")
        t, kind, *args = record
        if type(t) is not int or not last <= t < plan.decisions or not valid_command(plan, kind, args):
            raise ValueError("Invalid command or time in replay")
        last = t
        queue.setdefault(t, []).append((kind, *args))
    script = Script(plan)
    for t, row in enumerate(result["tape"]):
        if (not isinstance(row, list) or any(type(n) is not int for n in row)
                or row != script.resolve(t, queue.get(t, []))):
            raise ValueError(f"Commands disagree with recorded decision {t}")
    heat = Heat(plan)
    heat.interactive = False
    heat.queue = queue
    return heat


def check_replay(source, repeat):
    for field in (
        "inputs",
        "state_action_sha256",
        "metres",
        "controls_m",
        "hurdles",
        "fall_s",
        "points",
        "tape",
        "files",
    ):
        if source[field] != repeat[field]:
            raise ValueError(f"Replay disagreement in {field}")
