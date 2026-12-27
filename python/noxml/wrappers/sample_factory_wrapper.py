"""Sample Factory environment wrapper for NoxML (Godot RL Agents / Sample Factory parity)."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    gym = None
    spaces = None

from ..bridge import launch_env_processes
from ..gym_env import NoxMLVecEnv
from .gymnasium_wrapper import build_action_space

_BaseEnv = gym.Env if gym is not None else object


class NoxMLSampleFactoryEnv(_BaseEnv):  # type: ignore[misc]
    """Sample Factory vectorized multi-agent environment adapter (batched agents per worker)."""

    def __init__(
        self,
        full_env_name: str = "noxml_env",
        cfg: Optional[Any] = None,
        env_config: Optional[Dict[str, Any]] = None,
    ):
        self.full_env_name = full_env_name
        ec = dict(env_config or {})
        worker_idx = int(ec.get("worker_index", 0))
        vec_idx = int(ec.get("vector_index", 0))
        host = str(getattr(cfg, "noxml_host", ec.get("host", "127.0.0.1")))
        base_port = int(getattr(cfg, "noxml_port", ec.get("port", 5005))) + worker_idx * 16 + vec_idx
        exe_path = getattr(cfg, "noxml_exe", ec.get("exe_path", None))
        extra_args: Optional[Sequence[str]] = getattr(cfg, "noxml_args", ec.get("extra_args", None))
        seed = int(getattr(cfg, "seed", ec.get("seed", 42))) + worker_idx * 1000 + vec_idx

        self._procs = []
        if exe_path:
            self._procs, ports = launch_env_processes(exe_path, n_parallel=1, base_port=base_port, extra_args=extra_args)
            base_port = ports[0]

        self._vec = NoxMLVecEnv(host=host, port=base_port, seed=seed)
        self.behavior = self._vec.behavior
        self.num_agents = self._vec.num_envs
        self.is_multiagent = self.num_agents > 1
        self.observation_space = (
            spaces.Box(low=-np.inf, high=np.inf, shape=(self.behavior.obs_dim,), dtype=np.float32) if spaces else None
        )
        self.action_space = build_action_space(self.behavior.continuous_dim, self.behavior.discrete_branch_sizes)

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        obs, info = self._vec.reset()
        if self.is_multiagent:
            return [obs[i] for i in range(self.num_agents)], [{} for _ in range(self.num_agents)]
        return obs[0], info

    def step(self, actions: Any):
        n = self.num_agents
        arr = np.asarray(actions)
        cont, disc = None, None
        if self.behavior.continuous_dim > 0 and not self.behavior.discrete_branch_sizes:
            cont = arr.astype(np.float32).reshape(n, -1)
        else:
            disc = arr.astype(np.int32).reshape(n, -1)

        obs, rew, term, trunc, info = self._vec.step(continuous_actions=cont, discrete_actions=disc)
        if self.is_multiagent:
            return (
                [obs[i] for i in range(n)],
                [float(rew[i]) for i in range(n)],
                [bool(term[i]) for i in range(n)],
                [bool(trunc[i]) for i in range(n)],
                [{} for _ in range(n)],
            )
        return obs[0], float(rew[0]), bool(term[0]), bool(trunc[0]), info

    def close(self) -> None:
        self._vec.close()
        for p in self._procs:
            try:
                p.terminate()
            except OSError:
                pass


def register_sample_factory_env(env_name: str = "noxml_env") -> None:
    """Register NoxMLSampleFactoryEnv with Sample Factory's global env registry."""
    from sample_factory.envs.env_utils import register_env

    register_env(env_name, lambda full_env_name, cfg, env_config, render_mode=None: NoxMLSampleFactoryEnv(full_env_name, cfg, env_config))
