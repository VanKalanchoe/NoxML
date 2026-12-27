"""GAIL (Generative Adversarial Imitation Learning): discriminator trained on .nrec expert demos."""

from __future__ import annotations

import numpy as np


class GailDiscriminator:
    """Distinguishes expert (obs, action) pairs from policy rollouts and produces imitation rewards -log(1 - D(s, a))."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 128, lr: float = 3e-4):
        import torch
        import torch.nn as nn

        self.net = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.bce = nn.BCEWithLogitsLoss()

    def update(self, expert_obs: np.ndarray, expert_act: np.ndarray, policy_obs: np.ndarray, policy_act: np.ndarray) -> float:
        import torch

        exp_in = torch.from_numpy(np.concatenate([expert_obs, expert_act], axis=-1).astype(np.float32))
        pol_in = torch.from_numpy(np.concatenate([policy_obs, policy_act], axis=-1).astype(np.float32))
        exp_logits = self.net(exp_in)
        pol_logits = self.net(pol_in)
        loss = self.bce(exp_logits, torch.ones_like(exp_logits)) + self.bce(pol_logits, torch.zeros_like(pol_logits))
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        return float(loss.item())

    def compute_rewards(self, policy_obs: np.ndarray, policy_act: np.ndarray, strength: float = 1.0) -> np.ndarray:
        import torch

        with torch.no_grad():
            pol_in = torch.from_numpy(np.concatenate([policy_obs, policy_act], axis=-1).astype(np.float32))
            probs = torch.sigmoid(self.net(pol_in)).squeeze(-1).clamp(1e-5, 1.0 - 1e-5)
            return (strength * (-torch.log(1.0 - probs))).numpy().astype(np.float32)
