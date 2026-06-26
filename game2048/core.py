"""Core 2048 board logic — merge, move, spawn, game-over detection."""

from __future__ import annotations

import copy

import numpy as np

from game2048.types import UP, DOWN, LEFT, RIGHT


def merge_row_left(row: np.ndarray | list[int]) -> tuple[list[int], int]:
    """Merge a single row to the left.

    Returns (new_row, reward) where reward is the sum of merged tile values.
    Merged tiles cannot merge again in the same step.
    """
    values = [int(x) for x in row if x != 0]
    merged: list[int] = []
    reward = 0
    i = 0
    while i < len(values):
        if i + 1 < len(values) and values[i] == values[i + 1]:
            new_value = values[i] * 2
            merged.append(new_value)
            reward += new_value
            i += 2
        else:
            merged.append(values[i])
            i += 1
    merged += [0] * (len(row) - len(merged))
    return merged, reward


class Board2048:
    """Core 2048 board with no randomness beyond spawn."""

    def __init__(self, size: int = 4, seed: int | None = None) -> None:
        self.size = size
        self.board = np.zeros((size, size), dtype=np.int32)
        self.score = 0
        self.steps = 0
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def reset(self) -> np.ndarray:
        """Reset the board and spawn two initial tiles. Returns a board copy."""
        self.board = np.zeros((self.size, self.size), dtype=np.int32)
        self.score = 0
        self.steps = 0
        self.spawn_tile()
        self.spawn_tile()
        return self.copy_board()

    # ------------------------------------------------------------------
    # Tile spawning
    # ------------------------------------------------------------------

    def spawn_tile(self) -> bool:
        """Spawn a 2 (90 %) or 4 (10 %) on a random empty cell.

        Returns True if a tile was spawned, False if the board is full.
        """
        empty_positions = np.argwhere(self.board == 0)
        if len(empty_positions) == 0:
            return False
        idx = self.rng.integers(0, len(empty_positions))
        row, col = empty_positions[idx]
        value = 2 if self.rng.random() < 0.9 else 4
        self.board[row, col] = value
        return True

    # ------------------------------------------------------------------
    # Movement
    # ------------------------------------------------------------------

    def _apply_move(self, action: int) -> tuple[np.ndarray, int]:
        """Compute new board and reward for *action* without mutating state.

        Returns (new_board, reward).
        """
        new_board = self.board.copy()
        total_reward = 0

        if action == LEFT:
            for r in range(self.size):
                merged, reward = merge_row_left(new_board[r])
                new_board[r] = merged
                total_reward += reward

        elif action == RIGHT:
            for r in range(self.size):
                reversed_row = new_board[r, ::-1]
                merged, reward = merge_row_left(reversed_row)
                new_board[r] = merged[::-1]
                total_reward += reward

        elif action == UP:
            for c in range(self.size):
                col = new_board[:, c]
                merged, reward = merge_row_left(col)
                new_board[:, c] = merged
                total_reward += reward

        elif action == DOWN:
            for c in range(self.size):
                col = new_board[::-1, c]
                merged, reward = merge_row_left(col)
                new_board[:, c] = merged[::-1]
                total_reward += reward

        else:
            raise ValueError(f"Invalid action: {action}")

        return new_board, total_reward

    def move_without_spawn(self, action: int) -> tuple[np.ndarray, int, bool]:
        """Execute a move without spawning a new tile (useful for testing).

        Returns (new_board_copy, reward, moved).
        If the move is illegal the board is unchanged and moved is False.
        """
        new_board, reward = self._apply_move(action)
        moved = not np.array_equal(self.board, new_board)

        if moved:
            self.board = new_board

        return self.copy_board(), reward, moved

    def move(self, action: int) -> tuple[np.ndarray, int, bool, dict]:
        """Execute a move, spawn a tile, and update score / steps.

        Returns (board_copy, reward, moved, info).
        """
        _, reward, moved = self.move_without_spawn(action)

        if moved:
            self.score += reward
            self.steps += 1
            self.spawn_tile()

        info = {
            "score": self.score,
            "steps": self.steps,
            "max_tile": self.get_max_tile(),
            "empty_cells": self.get_empty_cells(),
            "moved": moved,
            "can_move": self.can_move(),
        }
        return self.copy_board(), reward, moved, info

    # ------------------------------------------------------------------
    # Game-over detection
    # ------------------------------------------------------------------

    def can_move(self) -> bool:
        """Return True if any legal move exists."""
        if np.any(self.board == 0):
            return True
        # Horizontal neighbours
        for r in range(self.size):
            for c in range(self.size - 1):
                if self.board[r, c] == self.board[r, c + 1]:
                    return True
        # Vertical neighbours
        for r in range(self.size - 1):
            for c in range(self.size):
                if self.board[r, c] == self.board[r + 1, c]:
                    return True
        return False

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def get_score(self) -> int:
        return self.score

    def get_max_tile(self) -> int:
        if self.board.max() == 0:
            return 0
        return int(self.board.max())

    def get_empty_cells(self) -> int:
        return int(np.sum(self.board == 0))

    def copy_board(self) -> np.ndarray:
        return self.board.copy()

    def clone(self) -> Board2048:
        """Return a deep copy of this Board2048 instance."""
        new_board = Board2048.__new__(Board2048)
        new_board.size = self.size
        new_board.board = self.board.copy()
        new_board.score = self.score
        new_board.steps = self.steps
        # Share the rng state for reproducibility but don't alias it
        new_board.rng = copy.deepcopy(self.rng)
        return new_board
