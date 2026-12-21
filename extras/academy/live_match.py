"""Race Academy checkpoints under the actual 24 m development exam rules."""

import argparse
from dataclasses import dataclass, replace, asdict
from datetime import datetime, UTC
import json
from pathlib import Path
import secrets
import sys

if __name__ == "__main__" and not __package__:
    # Also support running the Academy and Arena from sibling feature checkouts.
    # Keep the Academy pilots module out of the Arena's top-level namespace.
    here = Path(__file__).resolve().parent
    sys.path[:] = [p for p in sys.path if Path(p).resolve() != here]
    sys.path.append(str(here.parent))

from extra_meet import plain
from arena_runtime.registry import Registry
from academy.bell import Heat, Lane, PER_FRAME
from academy.environment import HOME, OUT

COACHES = ("Direct", "Progressive", "Academy", "Mixed", "Refreshers", "No vertical", "Running first")
DEFAULT = 333001
FIRST_SEED = 3301
# The random button samples a dedicated development range. No schedule file is loaded.
FRESH = range(35000000, 36000000)


@dataclass(frozen=True)
class Card:
    seed: int = FIRST_SEED
    unit: int = 128
    key: int = DEFAULT
    field: tuple = COACHES[:3]
    twin: str = ""  # nonempty in the clock experiment

    def __post_init__(self):
        if type(self.key) is not int or (self.key != DEFAULT and self.key not in FRESH):
            raise ValueError("Use the classroom start or a fresh classroom key")
        if type(self.seed) is not int or self.seed not in range(FIRST_SEED, FIRST_SEED + 16):
            raise ValueError("Unknown student")
        if type(self.unit) is not int or self.unit not in (64, 128):
            raise ValueError("Choose halfway or graduation")
        if (
            len(self.field) != 3
            or len(set(self.field)) != 3
            or set(self.field) - set(COACHES)
            or self.twin not in ("", *COACHES)
        ):
            raise ValueError("Unknown or repeated coach")

    @property
    def field_names(self):
        return (self.twin, self.twin) if self.twin else self.field

    @property
    def names(self):
        return [f"{coach} {self.seed} u{self.unit:03}" for coach in self.field_names]

    @property
    def title(self):
        return "THE SECOND CLOCK" if self.twin else "THE 24 M FINAL"


def catalog():
    return Registry([HOME / "athletes", HOME / "graduates"])


def race(card, roster):
    lanes = []
    for i, name in enumerate(card.names):
        entry = roster[name]
        if entry.mode != "academy":
            raise ValueError("Select an Academy checkpoint")
        lanes.append(Lane(entry.load(), card.key, 20 if card.twin and i == 1 else 12))
    return Heat(lanes)


def receipt(card, roster, heat):
    return plain(
        dict(
            version="academy-final-1",
            card=asdict(card),
            actors=[dict(name=n, fingerprint=roster[n].fingerprint) for n in card.names],
            course=heat.lanes[0].body.bars,
            **heat.record(),
        )
    )


def verify(source, roster):
    data = json.loads(source.read_text())
    spec = data["card"]
    card = Card(**{**spec, "field": tuple(spec["field"])})
    heat = race(card, roster)
    heat.finish()
    expected = receipt(card, roster, heat)
    if json.dumps(expected, sort_keys=True) != json.dumps(data, sort_keys=True):
        raise ValueError("The decisions, trajectory, grade or checkpoint did not match")
    return card, heat


def rotate(options, current, delta=1):
    return options[(options.index(current) + delta) % len(options)]


class Final:
    """Small presentation state machine compatible with the Arena's event loop."""

    def __init__(self, roster, folder, card=None):
        self.card = card or Card()
        self.roster = roster
        self.folder = folder
        self.heat = self.saved = None
        self.close = False
        self.screen = "home"
        self.error = ""
        self.notice = self.timer = self.carry = self.tick_id = 0
        self.slow = False
        self.paused = ""

    @property
    def ms(self):
        return self.tick_id * 2

    def start(self):
        self.heat = race(self.card, self.roster)
        self.saved = None
        self.tick_id = 0
        self.slow = False
        self.timer = 3.0
        self.carry = 0.0
        self.screen = "count"

    def score(self):
        # The shared dispatcher offers C for applied Arena cues in result review.
        self.doc = {"applied": 0}
        data = receipt(self.card, self.roster, self.heat)
        self.screen = "results"
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S-%fZ")
            path = self.folder / f"final-{stamp}.json"
            with path.open("x") as f:
                json.dump(data, f, indent=2, allow_nan=False)
                f.write("\n")
            self.saved = path
        except OSError as exc:
            self.error = f"Race finished. Could not write the receipt. {exc}"

    def tick(self, dt):
        if self.screen == "count":
            self.timer -= dt
            if self.timer <= 0:
                self.screen = "live"
            return
        if self.screen not in ("live", "replay"):
            return
        # A stalled display may skip a redraw, never a motor decision.
        self.carry += dt * (0.25 if self.slow else 1.0)
        while self.carry >= 0.02 - 1e-10:
            self.carry -= 0.02
            if self.screen == "live":
                self.heat.next_frame()
                self.tick_id = self.heat.tick
                if self.heat.done:
                    self.screen = "score"
                    break
            else:
                self.tick_id = min(self.tick_id + PER_FRAME, self.heat.tick)
                if self.tick_id == self.heat.tick:
                    self.screen = "results"
                    break

    def blur(self):
        if self.screen in ("live", "replay", "count"):
            self.paused, self.screen = self.screen, "paused"

    def act(self, action, *args):
        if action == "key":
            self.key(*args)

    def key(self, k):
        if k == "escape":
            if self.screen == "home":
                self.close = True
            else:
                self.screen = "home"
        elif self.screen == "home":
            self.edit(k)
        elif self.screen in ("live", "paused", "replay", "count"):
            if k == "space":
                if self.screen == "paused":
                    self.screen = self.paused
                else:
                    self.blur()
            elif k in ("left", "right") and (
                self.screen == "replay" or self.screen == "paused" and self.paused == "replay"
            ):
                self.blur()
                self.tick_id = max(0, min(self.heat.tick, self.tick_id + (1 if k == "right" else -1)))
                self.carry = 0
            elif k == "s":
                self.slow = not self.slow
        elif self.screen == "results":
            if k in ("space", "s"):
                self.screen = "replay"
                self.tick_id = self.carry = 0
                self.slow = k == "s"
            elif k == "r":
                self.start()
            elif k == "c":
                self.screen = "home"
                self.edit(k)

    def edit(self, k):
        card = self.card
        if k == "space":
            self.start()
        elif k == "c":
            self.card = replace(card, twin="" if card.twin else "Academy")
        elif k in ("right", "left"):
            self.card = replace(
                card, seed=FIRST_SEED + (card.seed - FIRST_SEED + (1 if k == "right" else -1)) % 16
            )
        elif k == "u":
            self.card = replace(card, unit=192 - card.unit)
        elif k == "d":
            self.card = replace(card, key=DEFAULT)
        elif k == "r":
            key = secrets.choice(FRESH)
            while key == card.key:
                key = secrets.choice(FRESH)
            self.card = replace(card, key=key)
        elif k == "q" and not card.twin:
            other = COACHES[2:5]
            self.card = replace(card, field=COACHES[:3] if card.field == other else other)
        elif k in ("1", "2", "3"):
            if card.twin:
                if k == "1":
                    self.card = replace(card, twin=rotate(COACHES, card.twin))
            else:
                field = list(card.field)
                i = int(k) - 1
                available = [c for c in COACHES if c not in field or c == field[i]]
                field[i] = rotate(available, field[i])
                self.card = replace(card, field=tuple(field))


def main():
    import cv2 as cv
    import torch
    from arena_runtime.player import loop, loading
    from arena_runtime.projection import Screen
    from academy.match_art import Field

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fullscreen", action="store_true")
    p.add_argument("--clock", action="store_true", help="open the paired clock comparison")
    p.add_argument("--seed", type=int, default=FIRST_SEED)
    p.add_argument("--unit", type=int, default=128)
    p.add_argument("--key", type=int, default=DEFAULT)
    p.add_argument("--folder", type=Path, default=OUT / "live-finals")
    p.add_argument("--verify", type=Path, help="resimulate one classroom receipt and exit")
    a = p.parse_args()
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    roster = catalog()
    if a.verify:
        card, heat = verify(a.verify, roster)
        print("Verified", card.title, card.key, heat.ms, "ms", len(heat.lanes), "lanes")
        return
    d = Final(roster, a.folder, Card(a.seed, a.unit, a.key, twin="Academy" if a.clock else ""))
    screen = Screen(a.fullscreen)
    try:
        loading(screen, "Opening the Academy stadium…")
        ui = Field(roster)
        ui.warm()
        loop(d, ui, screen)
    finally:
        screen.close()


if __name__ == "__main__":
    main()
