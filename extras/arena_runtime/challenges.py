"""Starting-line suggestions. Never read a result or run a policy to choose a field."""

from dataclasses import dataclass
from functools import lru_cache
import json
import re

from arena_runtime.registry import HERE
from arena_runtime.settings import Ticket


@dataclass(frozen=True)
class Challenge:
    name: str
    title: str
    question: str
    ticket: Ticket


PICKS = (
    ("photo-lab", "The crowd experiment", "Can the crowd turn a clean jump into a crash?"),
    ("learning", "First steps", "Does the latest checkpoint always travel furthest?"),
    ("tidal-pool", "Turn the tide", "Who keeps moving when the current reverses?"),
    ("relay-on-ice", "Two surprises", "Which is harder to recover from, ice or weak motors?"),
)


@lru_cache(maxsize=1)
def arena_cards():
    return tuple(
        Challenge(
            name,
            title,
            question,
            Ticket(**json.loads((HERE / "examples" / (name + ".json")).read_text())),
        )
        for name, title, question in PICKS
    )


def heats(seed):
    # The same three predeclared tickets as extras/academy/tickets. Vary only
    # the training seed. This branch can run without the study checkout.
    def student(coach, unit=128):
        return f"{coach} {seed} u{unit:03d}"

    def course(coaches):
        return Ticket(
            "hurdles",
            tuple(student(c) for c in coaches),
            45330110,
            heights=(12, 22, 32, 32, 22, 12, 26),
            first_cm=600,
            gap_cm=700,
        )

    return (
        Challenge(
            "ages",
            "Three ages",
            "Balance, running, graduation. Who stays on their feet?",
            Ticket("earth", tuple(student("Academy", k) for k in (4, 28, 128)), 45330110),
        ),
        Challenge(
            "rematch",
            "Race or prepare?",
            "Do low bars or other skills help over seven hurdles?",
            course(("Direct", "Progressive", "Academy")),
        ),
        Challenge(
            "remix",
            "Same lessons, new order",
            "Which timetable would you bet on?",
            course(("Academy", "Mixed", "Refreshers")),
        ),
    )


def available(registry):
    """Only offer the challenges for which the required checkpoints are loaded."""
    found = {n for n in registry.names if registry[n].mode == "academy"}
    groups = sorted(
        {
            int(match[1])
            for n in found
            if (match := re.fullmatch(r"Academy ([0-9]{4}) u128", n))
            and 3301 <= int(match[1]) <= 3316
        }
    )
    series = {}
    for seed in groups:
        cards = tuple(c if set(c.ticket.names) <= found else None for c in heats(seed))
        if any(cards):
            series[seed] = cards
    return series
