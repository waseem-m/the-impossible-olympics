import mujoco as mj
import numpy as np
from running import GEOMS, WALK_GEOMS


class Skeleton:
    """Sample capsule endpoints in metres using a separate MuJoCo workspace."""

    def __init__(self, model, body, origin):
        self.model, self.data = model, mj.MjData(model)
        self.origin = origin
        ids = [model.geom(i).id for i in (GEOMS if body == "cat" else WALK_GEOMS)]
        self.ids = ids
        self.radius = model.geom_size[ids, 0].tolist()
        self.half = model.geom_size[ids, 1, None]

    def pose(self, q):
        d = self.data
        d.qpos[:] = q
        mj.mj_fwdPosition(self.model, d)
        centres = d.geom_xpos[self.ids][:, [0, 2]]
        centres[:, 0] -= self.origin
        axis = d.geom_xmat[self.ids][:, [2, 8]] * self.half
        return np.c_[centres - axis, centres + axis].round(5).tolist()
