"""400-action development horizon. No study settings or training files are modified."""
from functools import lru_cache
import numpy as np
import mujoco as mj
from arena import Race, rng

N = 400


@lru_cache(maxsize=12)
def worlds(camp, seed, episode):
    if camp == "Blitz":
        return np.zeros((N, 6), dtype=np.int8)
    assert camp in ("Atlas", "Jolt")
    row = rng(seed, episode, 0).permutation([0, 0, 0, 1, 2, 3])
    tape = np.tile(row, (N, 1)).astype(np.int8)
    if camp == "Jolt":
        # Two expected swaps per lane per episode. Independent fresh matchings and coins.
        matches = rng(seed, episode, 1).permuted(np.tile(np.arange(3), (N-1, 1)), axis=1)
        coins = rng(seed, episode, 2).random((N-1, 3)) < 2/(N-1)
        for t in np.flatnonzero(coins.any(1)):
            earth = np.flatnonzero(row == 0)[coins[t]]
            other = np.flatnonzero(row != 0)[matches[t, coins[t]]]
            row[earth], row[other] = row[other], row[earth]
            tape[t+1:] = row
    return tape


class Race20(Race):
    def __init__(self, camp, seed, lane):
        super().__init__(camp, seed, lane)
        self.applied = np.zeros(N, dtype=np.int8)

    def obs(self):
        obs = super().obs()
        obs[-1] = (N-self.t)/N
        return obs

    def reset(self, *, seed=None, options=None):
        if options is None:
            self.epoch += 1
            options = {"tape": worlds(self.camp, self.seed_id, self.epoch)[:, self.lane]}
            seed = int(rng(self.seed_id, self.epoch, 10+self.lane).integers(2**32))
        assert len(options["tape"]) == N
        return super().reset(seed=seed, options=options)

    def step(self, u):
        before = self.data.qpos[0]
        self.applied[self.t] = self.w
        self.data.ctrl[:] = self.mult * u
        mj.mj_step(self.model, self.data, nstep=5)
        self.t += 1
        done = self.t == N
        if done:
            self.last = (self.applied.copy(), self.start, self.data.qpos[0] - self.x0)
        elif self.tape[self.t] != self.w:
            self.world(self.tape[self.t])
        return self.obs(), float(self.data.qpos[0] - before), done, False, {}
