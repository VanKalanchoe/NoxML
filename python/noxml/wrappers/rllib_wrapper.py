"""Ray RLlib MultiAgentEnv wrapper for NoxML (Godot RL Agents / Ray RLlib parity)."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

try:
    from gymnasium import spaces
except ImportError:
    spaces = None

try:
    from ray.rllib.env.multi_agent_env import MultiAgentEnv
except ImportError:
    MultiAgentEnv = object  # type: ignore

from ..bridge import launch_env_processes
from ..gym_env import NoxMLVecEnv
from .gymnasium_wrapper import build_action_space


class NoxMLRLlibEnv(MultiAgentEnv):  # type: ignore[misc]
    """Drop-in Ray RLlib MultiAgentEnv wrapping a NoxML live editor or headless NoxRuntime session."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        cfg = dict(config or {})
        host = str(cfg.get("host", "127.0.0.1"))
        worker_index = int(cfg.get("worker_index", 0))
        base_port = int(cfg.get("port", 5005)) + worker_index
        exe_path = cfg.get("exe_path")
        extra_args = cfg.get("extra_args")
        seed = int(cfg.get("seed", 42)) + worker_index * 1000

        self._procs = []
        if exe_path:
            self._procs, ports = launch_env_processes(exe_path, n_parallel=1, base_port=base_port, extra_args=extra_args)
            base_port = ports[0]

        self._vec = NoxMLVecEnv(host=host, port=base_port, seed=seed)
        self.behavior = self._vec.behavior
        self.agents = [f"agent_{i}" for i in range(self._vec.num_envs)]
        self.possible_agents = list(self.agents)
        self._agent_ids = set(self.agents)

        obs_sp = spaces.Box(low=-np.inf, high=np.inf, shape=(self.behavior.obs_dim,), dtype=np.float32) if spaces else None
        act_sp = build_action_space(self.behavior.continuous_dim, self.behavior.discrete_branch_sizes)
        self.observation_space = obs_sp
        self.action_space = act_sp
        self.observation_spaces = {a: obs_sp for a in self.agents}
        self.action_spaces = {a: act_sp for a in self.agents}
        if MultiAgentEnv is not object:
            super().__init__()

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, dict]]:
        obs, info = self._vec.reset()
        masks = info.get("action_masks")
        obs_dict = {f"agent_{i}": obs[i] for i in range(obs.shape[0])}
        info_dict = {
            f"agent_{i}": ({"action_mask": masks[i]} if masks is not None else {})
            for i in range(obs.shape[0])
        }
        return obs_dict, info_dict

    def step(
        self, action_dict: Dict[str, Any]
    ) -> Tuple[
        Dict[str, np.ndarray],
        Dict[str, float],
        Dict[str, bool],
        Dict[str, bool],
        Dict[str, dict],
    ]:
        n = self._vec.num_envs
        cont = np.zeros((n, self.behavior.continuous_dim), dtype=np.float32) if self.behavior.continuous_dim > 0 else None
        disc = np.zeros((n, len(self.behavior.discrete_branch_sizes)), dtype=np.int32) if self.behavior.discrete_branch_sizes else None

        for i in range(n):
            a = action_dict.get(f"agent_{i}")
            if a is None:
                continue
            if cont is not None and disc is None:
                cont[i] = np.asarray(a, dtype=np.float32).reshape(-1)
            elif disc is not None and cont is None:
                disc[i] = np.asarray(a, dtype=np.int32).reshape(-1)
            elif isinstance(a, dict):
                if cont is not None and "continuous" in a:
                    cont[i] = np.asarray(a["continuous"], dtype=np.float32).reshape(-1)
                if disc is not None and "discrete" in a:
                    disc[i] = np.asarray(a["discrete"], dtype=np.int32).reshape(-1)

        obs, rew, term, trunc, info = self._vec.step(continuous_actions=cont, discrete_actions=disc)
        masks = info.get("action_masks")
        obs_dict = {f"agent_{i}": obs[i] for i in range(n)}
        rew_dict = {f"agent_{i}": float(rew[i]) for i in range(n)}
        term_dict = {f"agent_{i}": bool(term[i]) for i in range(n)}
        trunc_dict = {f"agent_{i}": bool(trunc[i]) for i in range(n)}
        term_dict["__all__"] = bool(np.all(term))
        trunc_dict["__all__"] = bool(np.all(trunc))
        info_dict = {
            f"agent_{i}": ({"action_mask": masks[i]} if masks is not None else {})
            for i in range(n)
        }
        return obs_dict, rew_dict, term_dict, trunc_dict, info_dict

    def close(self) -> None:
        self._vec.close()
        for p in self._procs:
            try:
                p.terminate()
            except OSError:
                pass


def register_rllib_env(env_name: str = "noxml_env") -> None:
    """Register NoxMLRLlibEnv with Ray Tune / RLlib so PPOConfig().environment(env_name) works out of the box."""
    from ray.tune.registry import register_env

    register_env(env_name, lambda cfg: NoxMLRLlibEnv(cfg))
