"""Curriculum learning scheduler and domain randomization parameter sampler."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np


@dataclass
class CurriculumLesson:
    name: str
    params: Dict[str, float]
    reward_threshold: float = float("inf")
    min_episodes: int = 20


class CurriculumScheduler:
    """Advances environment parameters automatically as rolling mean reward crosses lesson thresholds."""

    def __init__(self, lessons: List[CurriculumLesson]):
        assert lessons, "CurriculumScheduler requires at least one lesson"
        self.lessons = lessons
        self.index = 0
        self._episodes_in_lesson = 0

    @property
    def current(self) -> CurriculumLesson:
        return self.lessons[self.index]

    def update(self, recent_mean_reward: float, completed_episodes: int = 1) -> Dict[str, float]:
        self._episodes_in_lesson += completed_episodes
        if (
            self.index + 1 < len(self.lessons)
            and self._episodes_in_lesson >= self.current.min_episodes
            and recent_mean_reward >= self.current.reward_threshold
        ):
            self.index += 1
            self._episodes_in_lesson = 0
        return dict(self.current.params)


class DomainRandomizer:
    """Samples uniform randomized physics/environment parameters per episode."""

    def __init__(self, ranges: Dict[str, Tuple[float, float]], seed: int = 42):
        self.ranges = ranges
        self.rng = np.random.default_rng(seed)

    def sample(self) -> Dict[str, float]:
        return {k: float(self.rng.uniform(lo, hi)) for k, (lo, hi) in self.ranges.items()}
