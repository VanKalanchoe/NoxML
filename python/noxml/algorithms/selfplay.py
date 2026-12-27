"""Self-Play opponent snapshot pool with Elo rating tracker (for competitive 1v1 / team games)."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, List

import numpy as np


@dataclass
class OpponentSnapshot:
    step: int
    state_dict: Any
    elo: float = 1200.0


class SelfPlayPool:
    """Maintains historical policy snapshots and samples opponents by Elo/recency."""

    def __init__(self, max_snapshots: int = 20, play_against_latest_prob: float = 0.5, seed: int = 42):
        self.max_snapshots = max_snapshots
        self.play_against_latest_prob = play_against_latest_prob
        self.snapshots: List[OpponentSnapshot] = []
        self.current_elo: float = 1200.0
        self.rng = np.random.default_rng(seed)

    def save_snapshot(self, step: int, model) -> None:
        snap = OpponentSnapshot(step=step, state_dict=copy.deepcopy(model.state_dict()), elo=self.current_elo)
        self.snapshots.append(snap)
        if len(self.snapshots) > self.max_snapshots:
            self.snapshots.pop(0)

    def sample_opponent(self) -> OpponentSnapshot | None:
        if not self.snapshots:
            return None
        if self.rng.random() < self.play_against_latest_prob:
            return self.snapshots[-1]
        idx = int(self.rng.integers(0, len(self.snapshots)))
        return self.snapshots[idx]

    def record_match(self, opponent: OpponentSnapshot, score: float, k_factor: float = 32.0) -> None:
        """Update Elo after match (score: 1.0 = win, 0.5 = draw, 0.0 = loss)."""
        expected = 1.0 / (1.0 + 10.0 ** ((opponent.elo - self.current_elo) / 400.0))
        delta = k_factor * (score - expected)
        self.current_elo += delta
        opponent.elo -= delta
