"""Abstract base classes for all agents."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class BaseAgent(ABC):
    """Every agent must implement ``select_action``."""

    @abstractmethod
    def select_action(
        self,
        obs: np.ndarray,
        info: dict | None = None,
        training: bool = False,
    ) -> int:
        ...

    def reset(self) -> None:
        """Called at the start of each episode. Override if needed."""
        pass


class TrainableAgent(BaseAgent):
    """Extended interface for agents that can learn from experience."""

    def observe(self, transition: dict) -> None:
        raise NotImplementedError

    def train_step(self, batch: dict) -> float:
        raise NotImplementedError

    def save(self, path: str) -> None:
        raise NotImplementedError

    def load(self, path: str) -> None:
        raise NotImplementedError
