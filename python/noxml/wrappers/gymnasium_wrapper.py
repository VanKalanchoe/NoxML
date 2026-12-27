"""Standard Gymnasium.Env wrapper for CleanRL, Sample Factory, and Ray RLlib."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    gym = None
    spaces = None

from ..gym_env import NoxMLVecEnv


def build_action_space(cont_dim: int, disc_sizes):
    if spaces is None:
        return None
    if cont_dim > 0 and not disc_sizes:
        return spaces.Box(low=-1.0, high=1.0, shape=(cont_dim,), dtype=np.float32)
    if cont_dim == 0 and len(disc_sizes) == 1:
        return spaces.Discrete(int(disc_sizes[0]))
    if cont_dim == 0 and len(disc_sizes) > 1:
        return spaces.MultiDiscrete([int(s) for s in disc_sizes])
    return spaces.Dict(
        {
            "continuous": spaces.Box(low=-1.0, high=1.0, shape=(cont_dim,), dtype=np.float32),
            "discrete": spaces.MultiDiscrete([int(s) for s in disc_sizes]),
        }
    )


class NoxMLGymEnv(gym.Env if gym is not None else object):
    """Single-agent Gymnasium environment backed by NoxMLVecEnv."""

    metadata = {"render_modes": []}

    def __init__(self, host: str = "127.0.0.1", port: int = 5005, seed: int = 42):
        self._vec = NoxMLVecEnv(host=host, port=port, seed=seed)
        beh = self._vec.behavior
        if spaces is not None:
            self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(beh.obs_dim,), dtype=np.float32)
            self.action_space = build_action_space(beh.continuous_dim, beh.discrete_branch_sizes)

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, Dict]:
        obs, info = self._vec.reset()
        return obs[0], info

    def step(self, action):
        beh = self._vec.behavior
        cont, disc = None, None
        if isinstance(action, dict):
            cont = np.asarray(action["continuous"], dtype=np.float32).reshape(1, -1)
            disc = np.asarray(action["discrete"], dtype=np.int32).reshape(1, -1)
        elif beh.continuous_dim > 0:
            cont = np.asarray(action, dtype=np.float32).reshape(1, -1)
        else:
            disc = np.asarray(action, dtype=np.int32).reshape(1, -1)
        obs, rew, term, trunc, info = self._vec.step(continuous_actions=cont, discrete_actions=disc)
        return obs[0], float(rew[0]), bool(term[0]), bool(trunc[0]), info

    def close(self) -> None:
        self._vec.close()
