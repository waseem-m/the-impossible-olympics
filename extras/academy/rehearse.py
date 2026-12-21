"""Exercise the real challenge picker and replay every available Academy ticket."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch

HOME = Path(__file__).resolve().parent
if __name__ == "__main__" and not __package__:
    sys.path[:] = [p for p in sys.path if Path(p).resolve() != HOME]

from arena_runtime.challenges import heats
from arena_runtime.desk import Desk
from arena_runtime.race import rerun
from arena_runtime.registry import Registry
from arena_runtime.settings import Ticket


def digest(doc):
    return sha256(json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def check(extra):
    """For every seed, keep the same challenge, key, clock and opponents."""
    public = HOME / "athletes"
    menu = Registry([public, extra])
    full = any(name == "Academy 3302 u004" for name in menu.names)
    seeds = list(range(3301, 3317))
    records = []
    with TemporaryDirectory() as temp:
        for i, seed in enumerate(seeds):
            fields = {}
            for index, card in enumerate(heats(seed)):
                lobby = Desk(menu, Ticket(key=45017600), Path(temp))
                assert list(lobby.cohorts) == seeds
                lobby.key("q")
                for _ in range(i):
                    lobby.key("right")
                assert lobby.student == seed
                lobby.key(str(index + 5))
                if not (full or seed == 3301) and card.name == "ages":
                    # The compact graduate catalog has no early actors for this seed.
                    assert lobby.screen == "challenges" and lobby.film is None
                    continue
                assert lobby.screen == "home" and lobby.ticket == card.ticket
                assert lobby.ticket.key == 45330110 and lobby.ticket.seconds == 20
                lobby.key("space")
                doc = lobby.race.finish()
                assert not doc["events"] and doc["scope"] == "development exhibition"
                if seed == 3301:
                    expected = HOME / "tickets" / "receipts" / (card.name + ".json")
                    assert doc == json.loads(expected.read_bytes())
                assert rerun(doc, menu).receipt() == doc
                fields[card.name] = doc
                records.append(
                    dict(
                        seed=seed,
                        challenge=card.name,
                        receipt=digest(doc),
                        winners=doc["winners"],
                        poses=sum(row["substeps"] + 1 for row in doc["lanes"]),
                        falls=sum(row["fall"] for row in doc["lanes"]),
                        trajectories=[row["trace"] for row in doc["lanes"]],
                    )
                )
            one, two = fields["rematch"], fields["remix"]
            assert one["layout"] == two["layout"]
            assert one["lanes"][2]["name"] == f"Academy {seed} u128"
            assert one["lanes"][2] == two["lanes"][0]
            print(
                seed,
                len(fields),
                "challenges recorded and replayed. Both Academy lanes agree.",
                flush=True,
            )
    assert len(records) == (48 if full else 33)
    return dict(
        entries=len(menu.names),
        challenges=len(records),
        start=45330110,
        scope="Exhibition only. Same reset for all challenges.",
        results=records,
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--extra", type=Path, default=HOME / "graduates")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if not args.verify and args.path.exists():
        p.error("Supply a fresh path or use --verify")
    torch.set_num_threads(1)
    doc = check(args.extra)
    if args.verify:
        assert doc == json.loads(args.path.read_bytes())
    else:
        with args.path.open("x") as f:
            json.dump(doc, f, indent=2)
            f.write("\n")
    print(doc["entries"], "choices and", doc["challenges"], "verified races")
