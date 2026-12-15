"""Secondary clearance check, including between two recorded physics frames."""
import numpy as np
from geometry import distance
from tools.between import chain, sweep


def clearance(e):
    q=e.trace[:e.stop+1]
    rig=chain("cat")
    # Root-to-outermost-surface upper bound over all joint rotations.
    reach=float(np.max(rig.arms[0]+rig.radii))+.055
    x=q[:,0]-q[0,0]
    lower=np.minimum(x[1:],x[:-1])
    upper=np.maximum(x[1:],x[:-1])
    nearest=np.inf
    status="separated"
    for where,h in e.bars:
        relevant=np.flatnonzero((upper>=where-reach)&(lower<=where+reach))
        start=int(relevant[0])
        section=q[start:relevant[-1]+2]
        p=np.asarray([rig.pose(row,q[0,0]) for row in section])
        d=distance(p,rig.radii,where,h)
        a=sweep("cat",section,where-x[start],h,d)
        nearest=min(nearest,a["sampled_mm"])
        if a["interpolation"]=="overlap" or status=="separated":
            status=a["interpolation"]
    return [status,round(nearest,5)]
