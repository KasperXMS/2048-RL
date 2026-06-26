"""Heuristic agent for 2048 — evaluates moves using hand-crafted features."""

from __future__ import annotations

import numpy as np

from agents.base import BaseAgent
from game2048.core import Board2048


def _log_board(board: np.ndarray) -> np.ndarray:
    """Return log2-encoded board (0 stays 0)."""
    log_b = np.zeros_like(board, dtype=np.float32)
    non_zero = board > 0
    log_b[non_zero] = np.log2(board[non_zero]).astype(np.float32)
    return log_b


def _empty_cells(board: np.ndarray) -> float:
    return float(np.sum(board == 0))


def _merge_score_log(merge_score: int) -> float:
    return float(np.log2(merge_score + 1.0))


def _max_tile_in_corner(board: np.ndarray) -> float:
    max_val = board.max()
    if max_val == 0:
        return 0.0
    corners = [
        board[0, 0],
        board[0, -1],
        board[-1, 0],
        board[-1, -1],
    ]
    return 1.0 if max_val in corners else 0.0


def _monotonicity(log_b: np.ndarray) -> float:
    """Higher is better — measures how monotone each row/column is."""
    score = 0.0
    size = log_b.shape[0]
    # Rows
    for r in range(size):
        diffs = np.diff(log_b[r])
        score += max(np.sum(diffs), -np.sum(diffs))
    # Columns
    for c in range(size):
        diffs = np.diff(log_b[:, c])
        score += max(np.sum(diffs), -np.sum(diffs))
    return float(score)


def _smoothness_penalty(log_b: np.ndarray, raw_board: np.ndarray) -> float:
    """Penalty for large log-level differences between adjacent non-zero tiles."""
    penalty = 0.0
    size = raw_board.shape[0]
    for r in range(size):
        for c in range(size):
            if raw_board[r, c] == 0:
                continue
            if c + 1 < size and raw_board[r, c + 1] != 0:
                penalty += abs(log_b[r, c] - log_b[r, c + 1])
            if r + 1 < size and raw_board[r + 1, c] != 0:
                penalty += abs(log_b[r, c] - log_b[r + 1, c])
    return float(penalty)


def evaluate_board(
    board: np.ndarray,
    merge_score: int = 0,
    w_empty: float = 10.0,
    w_merge: float = 1.0,
    w_corner: float = 5.0,
    w_monotonicity: float = 2.0,
    w_smoothness: float = 1.0,
) -> float:
    """Compute a heuristic score for a board state."""
    log_b = _log_board(board)
    score = (
        w_empty * _empty_cells(board)
        + w_merge * _merge_score_log(merge_score)
        + w_corner * _max_tile_in_corner(board)
        + w_monotonicity * _monotonicity(log_b)
        - w_smoothness * _smoothness_penalty(log_b, board)
    )
    return float(score)


class HeuristicAgent(BaseAgent):
    """Greedy heuristic agent — picks the action with the highest heuristic score.

    Uses a clone of the board to simulate each action without modifying the
    real environment state.
    """

    def __init__(
        self,
        w_empty: float = 10.0,
        w_merge: float = 1.0,
        w_corner: float = 5.0,
        w_monotonicity: float = 2.0,
        w_smoothness: float = 1.0,
    ) -> None:
        self.w_empty = w_empty
        self.w_merge = w_merge
        self.w_corner = w_corner
        self.w_monotonicity = w_monotonicity
        self.w_smoothness = w_smoothness

    def select_action(
        self,
        obs: np.ndarray,
        info: dict | None = None,
        training: bool = False,
    ) -> int:
        valid_actions = (info or {}).get("valid_actions", [0, 1, 2, 3])
        if len(valid_actions) == 0:
            return 0

        raw_board = (info or {}).get("board", None)
        if raw_board is None:
            # Fall back: reconstruct from obs if possible (only works for raw/log2)
            raw_board = obs.astype(np.int32) if obs.max() <= 2048 else obs

        best_action = valid_actions[0]
        best_score = -float("inf")

        for action in valid_actions:
            score = self._evaluate_action(raw_board, action)
            if score > best_score:
                best_score = score
                best_action = action

        return best_action

    def _evaluate_action(self, raw_board: np.ndarray, action: int) -> float:
        """Simulate *action* on a clone and return heuristic score."""
        from game2048.types import UP, DOWN, LEFT, RIGHT

        clone = Board2048(size=raw_board.shape[0])
        clone.board = raw_board.copy()
        _, merge_score, moved = clone.move_without_spawn(action)
        if not moved:
            return -float("inf")

        return evaluate_board(
            clone.board,
            merge_score=merge_score,
            w_empty=self.w_empty,
            w_merge=self.w_merge,
            w_corner=self.w_corner,
            w_monotonicity=self.w_monotonicity,
            w_smoothness=self.w_smoothness,
        )
