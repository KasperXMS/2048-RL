"""Random agent for the 2048 environment."""

from __future__ import annotations

import numpy as np

from agents.base import BaseAgent


class RandomAgent(BaseAgent):
    """Selects actions uniformly at random, optionally restricted to valid actions."""

    def __init__(
        self,
        seed: int | None = None,
        use_action_mask: bool = True,
    ) -> None:
        self.rng = np.random.default_rng(seed)
        self.use_action_mask = use_action_mask

    def select_action(
        self,
        obs: np.ndarray,
        info: dict | None = None,
        training: bool = False,
    ) -> int:
        if self.use_action_mask and info is not None and "valid_actions" in info:
            valid_actions = info["valid_actions"]
            if len(valid_actions) > 0:
                return int(self.rng.choice(valid_actions))
        return int(self.rng.integers(0, 4))
