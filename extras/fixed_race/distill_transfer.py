"""Native observation and recovery adapters for cross-athlete KL practice."""
from types import SimpleNamespace
from unittest.mock import patch

import gymnasium as gym
import numpy as np

from athlete_audit.benchmark import reader
from tier1.lane import Lane
from tier1.obstacles import Track, ordinary


class Runner(Lane):
    def __init__(self, job, lane):
        super().__init__("biped", "T6", job["seed"], lane)
        self.parent = job["parent"]
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (413,), dtype=np.float32)
        self.sense = None

    def obs(self):
        if self.sense is None:
            self.sense, _ = reader(self.parent, self, 20, running=True)
        return self.sense()

    def reset(self, **kwargs):
        self.sense = None
        return super().reset(**kwargs)

    def __getstate__(self):
        return dict(vars(self), sense=None)


class CatHurdles(gym.Env):
    """Seven solid hurdles and the native specialist reward, shared by both arms."""
    def __init__(self, job, lane):
        self.recipe = job["parent"]["recipe"]
        self.seed, self.lane, self.episode = job["seed"], lane, 0
        self.action_space = gym.spaces.Box(-1., 1., (6,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (73,), dtype=np.float32)
        self.track = Track("cat", self.recipe)

    def begin(self):
        physical = int(np.random.SeedSequence([20261225, 79, self.key]).generate_state(1)[0])
        bars = tuple((x, h / 100) for x, h in self.layout)
        with patch("running.course", return_value=bars), patch("running.create", return_value=SimpleNamespace(seed=physical)):
            return self.track.begin(self.key, self.layout)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = np.random.default_rng([20261225, self.seed, self.lane, self.episode])
        self.episode += 1
        self.key = int(rng.integers(2**31))
        self.layout = ordinary("cat", self.key, ("ordinary", "height", "spacing", "both")[self.key % 4])
        self.actions = []
        return self.begin(), {}

    def step(self, action):
        self.actions.append(action.copy())
        obs, reward, done, truncated, info = self.track.e.step(action)
        return obs, reward, bool(done or self.track.e.stop), truncated, info

    def __getstate__(self):
        return {key: value for key, value in vars(self).items() if key != "track"}

    def __setstate__(self, state):
        vars(self).update(state)
        self.track = Track("cat", self.recipe)
        if hasattr(self, "actions"):
            self.begin()
            for action in self.actions:
                self.track.e.step(action)
