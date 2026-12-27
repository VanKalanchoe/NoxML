"""CleanRL-compatible vectorized environment wrapper for NoxML (Godot RL Agents / CleanRL parity)."""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

try:
    from gymnasium import spaces
except ImportError:
    spaces = None

from ..bridge import launch_env_processes
from ..gym_env import NoxMLVecEnv
from .gymnasium_wrapper import build_action_space


class NoxMLCleanRLVecEnv:
    """Drop-in CleanRL VectorEnv exposing single_observation_space, single_action_space, num_envs, reset(), step()."""

    def __init__(
        self,
        exe_path: Optional[str] = None,
        n_parallel: int = 1,
        host: str = "127.0.0.1",
        base_port: int = 5005,
        extra_args: Optional[Sequence[str]] = None,
        seed: int = 42,
    ):
        self._procs = []
        if exe_path:
            self._procs, ports = launch_env_processes(exe_path, n_parallel=n_parallel, base_port=base_port, extra_args=extra_args)
        else:
            ports = [base_port + i for i in range(n_parallel)]

        self._envs: List[NoxMLVecEnv] = [NoxMLVecEnv(host=host, port=p, seed=seed + i * 1000) for i, p in enumerate(ports)]
        self.behavior = self._envs[0].behavior
        self.num_envs = sum(e.num_envs for e in self._envs)
        self.single_observation_space = (
            spaces.Box(low=-np.inf, high=np.inf, shape=(self.behavior.obs_dim,), dtype=np.float32) if spaces else None
        )
        self.single_action_space = build_action_space(self.behavior.continuous_dim, self.behavior.discrete_branch_sizes)
        self.observation_space = self.single_observation_space
        self.action_space = self.single_action_space
        self._ep_returns = np.zeros(self.num_envs, dtype=np.float32)
        self._ep_lengths = np.zeros(self.num_envs, dtype=np.int32)

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None) -> Tuple[np.ndarray, dict]:
        obs_parts = [e.reset()[0] for e in self._envs]
        self._ep_returns.fill(0.0)
        self._ep_lengths.fill(0)
        return np.concatenate(obs_parts, axis=0), {}

    def step(self, actions: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
        obs_list, rew_list, term_list, trunc_list = [], [], [], []
        cursor = 0
        for e in self._envs:
            n = e.num_envs
            sub = actions[cursor : cursor + n]
            cursor += n
            cont, disc = None, None
            if self.behavior.continuous_dim > 0 and not self.behavior.discrete_branch_sizes:
                cont = np.asarray(sub, dtype=np.float32).reshape(n, -1)
            else:
                disc = np.asarray(sub, dtype=np.int32).reshape(n, -1)
            obs, rew, term, trunc, _ = e.step(continuous_actions=cont, discrete_actions=disc)
            obs_list.append(obs)
            rew_list.append(rew)
            term_list.append(term)
            trunc_list.append(trunc)

        obs_all = np.concatenate(obs_list, axis=0)
        rew_all = np.concatenate(rew_list, axis=0)
        term_all = np.concatenate(term_list, axis=0)
        trunc_all = np.concatenate(trunc_list, axis=0)

        self._ep_returns += rew_all
        self._ep_lengths += 1
        final_infos = []
        done = term_all | trunc_all
        for i in np.where(done)[0]:
            final_infos.append({"episode": {"r": float(self._ep_returns[i]), "l": int(self._ep_lengths[i])}})
            self._ep_returns[i] = 0.0
            self._ep_lengths[i] = 0

        info = {"final_info": final_infos} if final_infos else {}
        return obs_all, rew_all, term_all, trunc_all, info

    def close(self) -> None:
        for e in self._envs:
            e.close()
        for p in self._procs:
            try:
                p.terminate()
            except OSError:
                pass
