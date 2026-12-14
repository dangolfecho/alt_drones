import numpy as np
import gymnasium as gym

class NormalizePosGoal(gym.ObservationWrapper):
    OBS_MIN = np.array([-100.0, -100.0, 0.5])
    OBS_MAX = np.array([100.0, 100.0, 150.0])
    POS = slice(10, 13)
    GOAL = slice(21, 24)

    def __init__(self, env, obs_min=OBS_MIN, obs_max=OBS_MAX):
        super().__init__(env)
        self.lo, self.hi = np.asarray(obs_min), np.asarray(obs_max)

    def observation(self, obs):
        obs = np.array(obs, dtype=np.float64)
        for s in (self.POS, self.GOAL):
            obs[s] = (2.0 * (obs[s] - self.lo) / (self.hi - self.lo)) - 1.0
        return obs
