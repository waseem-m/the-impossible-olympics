"""Native Academy exam handoff for observation-only Biped evaluation."""
import numpy as np

VERSION = "academy-rear-edge-v1"


def handoff(e, view):
    if view != "academy" and not view.startswith("clinic:"):
        return
    if e.next < len(e.bars) and e.x > e.bars[e.next][0]:
        e.geometry()
        d, ids = e.view, e.ids
        rear = d.geom_xpos[ids, 0] - abs(d.geom_xmat[ids, 2])*e.halves - e.radii
        if np.min(rear) > e.bars[e.next][0]+.055:
            e.next += 1
