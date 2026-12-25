"""Versioned race lengths. Extended courses add new draws at the same spatial dose."""
from dataclasses import dataclass

from . import courses


@dataclass(frozen=True)
class Race:
    line: int
    cap: int
    repeats: int


PRIMARY = {("biped","running"): Race(50,40,1), ("cat","running"): Race(110,40,1),
           ("biped","hurdles"): Race(24,12,1), ("cat","hurdles"): Race(80,30,1)}
EXTENDED = {k: Race(v.line*2,v.cap*2,2) for k,v in PRIMARY.items()}
OLD_RUNNING_CAP = {"biped":20,"cat":25}
SECOND_DRAW = 15_000_000


def running(key,tier,easy,factor,level,repeats):
    # Each module uses the same width and severity distribution. The second
    # module has its own draw and an Earth lead-in and runout.
    return tuple(courses.Section((i+s.start)/repeats,(i+s.end)/repeats,s.law,s.strength)
                 for i in range(repeats)
                 for s in courses.template(key+i*SECOND_DRAW,tier,easy,factor,level))


def hurdles(key,body,tier,easy,factor,level,repeats):
    result=[]
    # Preserve the first module exactly. Join the second at one ordinary gap
    # from the last bar so the seam does not create a new spacing treatment.
    seam=10. if body=="cat" else 7.
    for i in range(repeats):
        block=courses.hurdles(key+i*SECOND_DRAW,body,tier,easy,factor,level)
        offset=result[-1][0]+seam-block[0][0] if result else 0.
        result.extend((x+offset,h) for x,h in block)
    return tuple(result)
