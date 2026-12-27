"""Vectorized environment wrapper over NoxMLClient (Gymnasium-compatible interface)."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from .bridge import BehaviorInfo, NoxMLClient, StepPacket, TcpClientTransport


class NoxMLVecEnv:
    """Single-behavior vectorized environment wrapper for fast PPO/SAC training."""

    def __init__(self, host: str = "127.0.0.1", port: int = 5005, seed: int = 42):
        self.client = NoxMLClient(TcpClientTransport(host=host, port=port))
        self.behaviors = self.client.handshake(seed=seed)
        if not self.behaviors:
            raise RuntimeError("NoxML environment reported 0 behaviors")
        self.behavior: BehaviorInfo = self.behaviors[0]
        self.num_envs: int = self.client.active_agent_count
        self._last_packet: Optional[StepPacket] = None
        self._seed_counter: int = seed + 1

    def reset(self) -> Tuple[np.ndarray, Dict]:
        pkt = self.client.receive_step()
        self._last_packet = pkt
        obs = np.stack(pkt.observations, axis=0)
        return obs, {"action_masks": np.stack(pkt.action_masks, axis=0) if pkt.action_masks and pkt.action_masks[0].size > 0 else None}

    def step(
        self,
        continuous_actions: Optional[np.ndarray] = None,
        discrete_actions: Optional[np.ndarray] = None,
        curriculum_params: Optional[Dict[str, float]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict]:
        assert self._last_packet is not None, "Call reset() before step()"
        pkt = self._last_packet
        n = len(pkt.agent_ids)

        resets = (pkt.end_reasons != 0).astype(np.uint8)
        seeds = np.arange(self._seed_counter, self._seed_counter + n, dtype=np.uint64)
        self._seed_counter += n

        cont_list = [
            continuous_actions[i] if continuous_actions is not None else np.zeros(0, dtype=np.float32)
            for i in range(n)
        ]
        disc_list = [
            discrete_actions[i] if discrete_actions is not None else np.zeros(0, dtype=np.int32)
            for i in range(n)
        ]

        self.client.send_actions(
            agent_ids=pkt.agent_ids,
            continuous_actions=cont_list,
            discrete_actions=disc_list,
            resets=resets,
            seeds=seeds,
            params=curriculum_params,
        )

        next_pkt = self.client.receive_step()
        self._last_packet = next_pkt
        obs = np.stack(next_pkt.observations, axis=0)
        rewards = next_pkt.rewards + next_pkt.group_rewards
        terminated = next_pkt.end_reasons == 1
        truncated = next_pkt.end_reasons == 2
        masks = np.stack(next_pkt.action_masks, axis=0) if next_pkt.action_masks and next_pkt.action_masks[0].size > 0 else None
        return obs, rewards, terminated, truncated, {"action_masks": masks, "metrics": next_pkt.metrics}

    def close(self) -> None:
        self.client.shutdown()
