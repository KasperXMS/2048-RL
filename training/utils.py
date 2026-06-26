"""Utility functions for DQN training."""

from __future__ import annotations

import numpy as np


def transform_reward(
    raw_reward: float,
    moved: bool,
    terminated: bool,
    config: dict,
) -> float:
    """Apply reward shaping for DQN training.

    - Valid move:   log2(merge_score + 1)
    - Invalid move: invalid_move_penalty  (-1.0)
    - Terminal:     additional terminal_penalty  (-10.0)
    """
    if moved:
        reward = float(np.log2(raw_reward + 1.0))
    else:
        reward = config["invalid_move_penalty"]

    if terminated:
        reward += config["terminal_penalty"]

    return float(reward)


def compute_input_dim(obs_mode: str, max_tile_power: int, size: int = 4) -> int:
    """Compute the flattened observation dimensionality."""
    if obs_mode == "onehot":
        return size * size * (max_tile_power + 1)
    # log2 or raw
    return size * size
