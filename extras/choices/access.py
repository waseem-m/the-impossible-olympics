"""Read the frozen timing engine from this repository or a sibling timing-rival checkout."""
from pathlib import Path
import os
import sys

from choices.core import sha

EXTRAS = Path(__file__).resolve().parent.parent
ENGINE = Path(os.environ.get("OLYMPICS_RIVAL_EXTRAS",EXTRAS)).resolve()
REQUIRED = {
    "rival/track.py":"a1cf3549b2749b78febf19921b98babf9e154ec21f094ca629aa37490952d178",
    "rival/game.py":"490ed23d21b0939e3611a533208f7c412842a1a47115ed896b3c239335a87ee0",
    "rival/evaluate.py":"70463780d1507258d520cfbc5bfafacd9887264959e6a45dab27532b6f0613ed",
    "rival/collect.py":"dfa3d79b08696f01911c2b5bbddfdc04099506167c691a8059c22cf2d852ec70",
    "rival/live_test.py":"260e1b975c950952ace6184802cf83b11dfa7e6691305afc11c34952fff256ee",
    "rival/PROTOCOL.md":"70233c357a2ca96f12fff88ce27af28c7e191a239137fe1d183e45eb8a35646d",
    "running.py":"41c88169ec2e36cd8da4fc86e8ca58ef6f33e12c4a80c3d40e0b715f078ed17e",
    "practice.py":"50394e8ffeebc99a02c7fa3b84e520e2cb2fcaff21b5e50b309097f2d94adab4",
    "walk.py":"3553195d0bfe4d266d963bf7d0698e0cb4ee2147b7bd1b6a71d47fef22566c3e",
    "live/actors.py":"bfe0a4c481e33df4262b3ec628fc602d8c1a9558ef486448c39a948b8523da44",
}


def check():
    if not (ENGINE/"rival/track.py").is_file():
        raise FileNotFoundError("Set OLYMPICS_RIVAL_EXTRAS to the timing-rival branch's extras folder.")
    for f,key in REQUIRED.items():
        assert sha(ENGINE/f)==key,f
        if not f.startswith("rival/"):
            assert sha(EXTRAS/f)==key,f
    if str(ENGINE) not in sys.path:
        sys.path.append(str(ENGINE))
    from rival import track
    assert track.BASE.parent==ENGINE


check()
