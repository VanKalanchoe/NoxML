"""PettingZoo ParallelEnv wrapper for multi-agent NoxML environments."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    from gymnasium import spaces
except ImportError:
    spaces = None

from ..gym_env import NoxMLVecEnv
from .gymnasium_wrapper import build_action_space


class NoxMLPettingZooEnv:
    """Multi-agent PettingZoo ParallelEnv adapter over NoxMLVecEnv."""

    metadata = {"name": "noxml_parallel_v0"}

    def __init__(self, host: str = "127.0.0.1", port: int = 5005, seed: int = 42):
        self._vec = NoxMLVecEnv(host=host, port=port, seed=seed)
        self.possible_agents: List[str] = [f"agent_{i}" for i in range(self._vec.num_envs)]
        self.agents: List[str] = list(self.possible_agents)
        beh = self._vec.behavior
        self.observation_spaces = {
            a: (spaces.Box(low=-np.inf, high=np.inf, shape=(beh.obs_dim,), dtype=np.float32) if spaces else None)
            for a in self.possible_agents
        }
        self.action_spaces = {
            a: build_action_space(beh.continuous_dim, beh.discrete_branch_sizes)
            for a in self.possible_agents
        }

    def reset(self, seed: Optional[int] = None, options=None) -> Tuple[Dict[str, np.ndarray], Dict[str, dict]]:
        self.agents = list(self.possible_agents)
        obs, info = self._vec.reset()
        return {a: obs[i] for i, a in enumerate(self.agents)}, {a: {} for a in self.agents}

    def step(self, actions: Dict[str, np.ndarray]):
        beh = self._vec.behavior
        n = len(self.possible_agents)
        cont, disc = None, None
        if beh.continuous_dim > 0 and not beh.discrete_branch_sizes:
            cont = np.stack([np.asarray(actions[a], dtype=np.float32) for a in self.possible_agents], axis=0)
        else:
            disc = np.stack([np.asarray(actions[a], dtype=np.int32).reshape(-1) for a in self.possible_agents], axis=0)
        obs, rew, term, trunc, info = self._vec.step(continuous_actions=cont, discrete_actions=disc)
        return (
            {a: obs[i] for i, a in enumerate(self.possible_agents)},
            {a: float(rew[i]) for i, a in enumerate(self.possible_agents)},
            {a: bool(term[i]) for i, a in enumerate(self.possible_agents)},
            {a: bool(trunc[i]) for i, a in enumerate(self.possible_agents)},
            {a: {} for a in self.possible_agents},
        )

    def close(self) -> None:
        self._vec.close()
