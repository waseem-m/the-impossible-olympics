"""A live, keyboard- or mouse-driven memory test for three trained athletes."""
import argparse
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
import json
from pathlib import Path
import secrets

import cv2 as cv
import numpy as np
import torch

from academy.bell import Heat, Lane
from academy.environment import Lesson
from academy.live_match import Final, rotate
from arena_runtime.registry import Registry
from extra_meet import plain
from memory.library import AGES, FIELD, LIBRARY, SEEDS, TITLES, name

DEFAULT = 414000
FRESH = range(41400000, 41500000)
TESTS = ("stand", "run", "recover", "race")
LESSONS = ("Hold the mark", "Run 16 m", "Surprise push", "24 m hurdles")
GROUPS = (("plain","coach","recent"), ("direct","coach","progressive"), ("review","coach","late"))
HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Test:
    seed: int = SEEDS[0]
    unit: int = 128
    key: int = DEFAULT
    arms: tuple = GROUPS[0]
    task: str = "stand"

    def __post_init__(self):
        if type(self.key) is not int or (self.key != DEFAULT and self.key not in FRESH):
            raise ValueError("Use a classroom key")
        if type(self.seed) is not int or self.seed not in SEEDS:
            raise ValueError("Unknown training seed")
        if type(self.unit) is not int or self.unit not in AGES or self.task not in TESTS:
            raise ValueError("Unknown checkpoint or task")
        if len(self.arms)!=3 or len(set(self.arms))!=3 or set(self.arms)-set(FIELD):
            raise ValueError("Select three distinct strategies")

    @property
    def names(self):
        return tuple(name(a,self.seed,self.unit) for a in self.arms)

    @property
    def field(self):
        return tuple(TITLES[a] for a in self.arms)

    @property
    def title(self):
        return LESSONS[TESTS.index(self.task)].upper()

    twin = ""


class Command(Lane):
    """Use the checked 8 ms lane and first-invalid-2-ms-sample logic on the other exams."""

    def __init__(self, policy, key, task):
        if task not in TESTS[:-1]:
            raise ValueError("Use the regular hurdle lane for races")
        self.body = e = Lesson(record=True)
        self.obs = e.begin(task,key)
        self.clock = e.limit // 125
        self.policy = policy
        self.initial = np.concatenate((e.data.qpos,e.data.qvel))
        self.opening = []
        self.actions = np.empty((e.limit,6),dtype=np.float32)
        self.result = self.bars = None


def event(card, roster):
    lanes = []
    for title in card.names:
        entry = roster[title]
        assert entry.mode == "academy"
        lanes.append(Lane(entry.load(),card.key) if card.task=="race"
                     else Command(entry.load(),card.key,card.task))
    return Heat(lanes)


def record(card, roster, heat):
    assert heat.done
    # Pass/fail tests do not award a win for greater distance or an earlier fall.
    return plain(dict(version="memory-1", card=asdict(card),
                      actors=[roster[n].fingerprint for n in card.names],
                      end=heat.tick, lanes=[lane.record() for lane in heat.lanes],
                      winners=heat.record()["winners"] if card.task=="race" else []))


def verify(path, roster):
    expected = json.loads(path.read_text())
    card = Test(**{**expected["card"], "arms":tuple(expected["card"]["arms"])})
    heat = event(card, roster)
    heat.finish()
    if json.dumps(record(card, roster, heat),sort_keys=True) != json.dumps(expected,sort_keys=True):
        raise ValueError("The live commands, weights, poses or verdicts changed")
    return card, heat


class Desk(Final):
    def start(self):
        self.heat = event(self.card,self.roster)
        self.saved = None
        self.tick_id = 0
        self.slow = False
        self.timer = 3.
        self.carry = 0.
        self.screen = "count"

    def score(self):
        self.doc = {"applied":0}
        proof = record(self.card,self.roster,self.heat)
        self.screen = "results"
        try:
            self.folder.mkdir(parents=True,exist_ok=True)
            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S-%fZ")
            path = self.folder / f"memory-{stamp}.json"
            with path.open("x") as f:
                json.dump(proof, f, indent=2, allow_nan=False)
                f.write("\n")
            self.saved = path
        except OSError as e:
            self.error = f"Could not write the receipt. {e}"

    def edit(self, k):
        a = self.card
        if k == "space":
            self.start()
        elif k == "c":
            self.card = replace(a,task=rotate(TESTS,a.task))
        elif k in TESTS:
            self.card = replace(a,task=k)
        elif k in ("left", "right"):
            self.card = replace(a,seed=rotate(SEEDS,a.seed,1 if k=="right" else -1))
        elif k == "u":
            self.card = replace(a,unit=rotate((4,28,64,128),a.unit))
        elif k == "r":
            key = secrets.choice(FRESH)
            while key == a.key:
                key = secrets.choice(FRESH)
            self.card = replace(a,key=key)
        elif k == "d":
            self.card = replace(a,key=DEFAULT)
        elif k == "q":
            self.card = replace(a,arms=rotate(GROUPS,a.arms) if a.arms in GROUPS else GROUPS[0])
        elif k in ("1","2","3"):
            i = int(k)-1
            field = list(a.arms)
            options = [t for t in FIELD if t not in field or t==field[i]]
            field[i] = rotate(options,field[i])
            self.card = replace(a,arms=tuple(field))


if __name__ == "__main__":
    from arena_runtime.player import loop, loading
    from arena_runtime.projection import Screen
    from memory.display import Board

    p = argparse.ArgumentParser()
    p.add_argument("--fullscreen", action="store_true")
    p.add_argument("--verify", type=Path)
    p.add_argument("--seed", type=int, default=SEEDS[0])
    p.add_argument("--task", choices=TESTS, default="stand")
    p.add_argument("--folder", type=Path, default=HERE.parent/"results/memory/live")
    args = p.parse_args()
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    roster = Registry(LIBRARY)
    if args.verify:
        card, heat = verify(args.verify, roster)
        print(card.names, card.task, card.key, heat.ms, "ms verified")
    else:
        desk = Desk(roster,args.folder,Test(seed=args.seed,task=args.task))
        window = Screen(args.fullscreen)
        try:
            loading(window,"Preparing the memory test…")
            view = Board(roster)
            view.warm()
            loop(desk,view,window)
        finally:
            window.close()
