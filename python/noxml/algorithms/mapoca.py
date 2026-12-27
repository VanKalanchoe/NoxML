"""MA-POCA (Multi-Agent Posthumous Credit Assignment) central attention critic building block."""

from __future__ import annotations

import numpy as np


def compute_counterfactual_baseline(
    agent_embeddings: np.ndarray,  # [B, N_agents, D]
    alive_mask: np.ndarray,        # [B, N_agents] 1.0 if active else 0.0
    critic_fn,                     # callable([B, D]) -> [B]
) -> np.ndarray:
    """Computes per-agent counterfactual baseline V(s_{-i}) by masking agent i out of team mean-pool."""
    b, n, d = agent_embeddings.shape
    baselines = np.zeros((b, n), dtype=np.float32)
    for i in range(n):
        m = alive_mask.copy()
        m[:, i] = 0.0
        denom = np.maximum(m.sum(axis=1, keepdims=True), 1.0)
        pooled = (agent_embeddings * m[:, :, None]).sum(axis=1) / denom
        baselines[:, i] = critic_fn(pooled)
    return baselines
