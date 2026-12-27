"""Stable-Baselines3 VecEnv wrapper with multi-process headless NoxRuntime / CartPole launcher."""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple, Type

import numpy as np

try:
    from gymnasium import spaces
    from stable_baselines3.common.vec_env.base_vec_env import VecEnv
except ImportError:
    spaces = None
    VecEnv = object  # type: ignore

from ..bridge import launch_env_processes
from ..gym_env import NoxMLVecEnv
from .gymnasium_wrapper import build_action_space


class NoxMLSB3VecEnv(VecEnv):  # type: ignore[misc]
    """Drop-in Stable-Baselines3 VecEnv supporting 1 or N parallel NoxML headless processes."""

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
        total_envs = sum(e.num_envs for e in self._envs)
        obs_space = spaces.Box(low=-np.inf, high=np.inf, shape=(self.behavior.obs_dim,), dtype=np.float32) if spaces else None
        act_space = build_action_space(self.behavior.continuous_dim, self.behavior.discrete_branch_sizes)
        if VecEnv is not object:
            super().__init__(total_envs, obs_space, act_space)
        else:
            self.num_envs = total_envs
            self.observation_space = obs_space
            self.action_space = act_space
        self._pending_actions = None

    def reset(self) -> np.ndarray:
        obs_parts = [e.reset()[0] for e in self._envs]
        return np.concatenate(obs_parts, axis=0)

    def step_async(self, actions: np.ndarray) -> None:
        self._pending_actions = actions

    def step_wait(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[dict]]:
        actions = self._pending_actions
        obs_list, rew_list, done_list, info_list = [], [], [], []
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
            obs, rew, term, trunc, info = e.step(continuous_actions=cont, discrete_actions=disc)
            obs_list.append(obs)
            rew_list.append(rew)
            done = term | trunc
            done_list.append(done)
            for i in range(n):
                d = {"TimeLimit.truncated": bool(trunc[i] and not term[i])}
                if info.get("action_masks") is not None:
                    d["action_mask"] = info["action_masks"][i]
                info_list.append(d)
        return np.concatenate(obs_list, axis=0), np.concatenate(rew_list, axis=0), np.concatenate(done_list, axis=0), info_list

    def close(self) -> None:
        for e in self._envs:
            e.close()
        for p in self._procs:
            try:
                p.terminate()
            except OSError:
                pass

    def get_attr(self, attr_name: str, indices=None):
        return [getattr(self, attr_name, None)] * self.num_envs

    def set_attr(self, attr_name: str, value: Any, indices=None) -> None:
        setattr(self, attr_name, value)

    def env_method(self, method_name: str, *method_args, indices=None, **method_kwargs):
        return [None] * self.num_envs

    def env_is_wrapped(self, wrapper_class: Type, indices=None) -> List[bool]:
        return [False] * self.num_envs
