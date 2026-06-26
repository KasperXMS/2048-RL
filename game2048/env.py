"""Gymnasium-style RL environment for 2048."""

from __future__ import annotations

import numpy as np

from game2048.core import Board2048
from game2048.render import render_board
from game2048.types import UP, DOWN, LEFT, RIGHT, ACTION_NAMES


def encode_onehot(board: np.ndarray, max_tile_power: int) -> np.ndarray:
    """Encode board as one-hot observation.

    Returns ndarray of shape (size, size, max_tile_power + 1), dtype float32.
    Level 0 = empty, level k = tile value 2^k.
    Tiles exceeding max_tile_power are clipped.
    """
    size = board.shape[0]
    obs = np.zeros((size, size, max_tile_power + 1), dtype=np.float32)
    for r in range(size):
        for c in range(size):
            value = int(board[r, c])
            if value == 0:
                level = 0
            else:
                level = int(np.log2(value))
                level = min(level, max_tile_power)
            obs[r, c, level] = 1.0
    return obs


class Game2048Env:
    """A lightweight, RL-ready 2048 environment.

    API::

        obs, info = env.reset()
        obs, reward, terminated, truncated, info = env.step(action)

    Actions: UP=0, DOWN=1, LEFT=2, RIGHT=3.

    Observation modes:
        "raw"    — original board values,       shape (4, 4)
        "log2"   — log2 encoded, 2→1, 4→2, …    shape (4, 4)
        "onehot" — one-hot per tile level,       shape (4, 4, max_tile_power+1)
    """

    def __init__(
        self,
        size: int = 4,
        seed: int | None = None,
        invalid_move_penalty: float = -1.0,
        obs_mode: str = "log2",
        max_tile_power: int = 15,
        max_steps: int | None = None,
    ) -> None:
        if obs_mode not in ("raw", "log2", "onehot"):
            raise ValueError(f"obs_mode must be 'raw', 'log2', or 'onehot', got '{obs_mode}'")

        self.size = size
        self.seed = seed
        self.invalid_move_penalty = invalid_move_penalty
        self.obs_mode = obs_mode
        self.max_tile_power = max_tile_power
        self.max_steps = max_steps

        self.board = Board2048(size=size, seed=seed)

    # ------------------------------------------------------------------
    # Valid actions
    # ------------------------------------------------------------------

    def get_valid_actions(self) -> list[int]:
        """Return the list of actions that would change the board.

        Does **not** modify the current environment state.
        """
        valid_actions: list[int] = []
        for action in (UP, DOWN, LEFT, RIGHT):
            clone = self.board.clone()
            _, _, moved = clone.move_without_spawn(action)
            if moved:
                valid_actions.append(action)
        return valid_actions

    # ------------------------------------------------------------------
    # Observation helpers
    # ------------------------------------------------------------------

    def get_observation(self) -> np.ndarray:
        """Return the current observation according to ``obs_mode``."""
        raw = self.board.copy_board()

        if self.obs_mode == "raw":
            return raw.astype(np.float32)

        if self.obs_mode == "log2":
            obs = np.zeros_like(raw, dtype=np.float32)
            non_zero = raw > 0
            obs[non_zero] = np.log2(raw[non_zero]).astype(np.float32)
            return obs

        # onehot
        return encode_onehot(raw, self.max_tile_power)

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------

    def reset(self) -> tuple[np.ndarray, dict]:
        """Reset the environment and return (obs, info)."""
        raw_board = self.board.reset()
        obs = self.get_observation()
        valid_actions = self.get_valid_actions()
        info = {
            "board": raw_board,
            "score": 0,
            "steps": 0,
            "max_tile": self.board.get_max_tile(),
            "empty_cells": self.board.get_empty_cells(),
            "terminated": False,
            "valid_actions": valid_actions,
        }
        return obs, info

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Execute one step and return (obs, reward, terminated, truncated, info).

        Raises ``ValueError`` if *action* is not in {0, 1, 2, 3}.
        """
        if action not in ACTION_NAMES:
            raise ValueError(f"Invalid action: {action}. Must be 0-3.")

        _, merge_score, moved, _ = self.board.move(action)

        if moved:
            reward = float(merge_score)
        else:
            reward = self.invalid_move_penalty

        terminated = not self.board.can_move()
        truncated = (
            self.board.steps >= self.max_steps
            if self.max_steps is not None
            else False
        )

        raw_board = self.board.copy_board()
        obs = self.get_observation()
        valid_actions = self.get_valid_actions()
        info = {
            "board": raw_board,
            "score": self.board.get_score(),
            "steps": self.board.steps,
            "max_tile": self.board.get_max_tile(),
            "empty_cells": self.board.get_empty_cells(),
            "moved": moved,
            "merge_score": merge_score,
            "terminated": terminated,
            "truncated": truncated,
            "valid_actions": valid_actions,
        }
        return obs, reward, terminated, truncated, info

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def render(self) -> str:
        """Return a human-readable string of the current state."""
        return render_board(
            self.board.copy_board(),
            self.board.get_score(),
            self.board.steps,
            self.board.get_max_tile(),
        )
