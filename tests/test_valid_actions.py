"""Tests for get_valid_actions()."""

import numpy as np

from game2048.env import Game2048Env
from game2048.types import LEFT, RIGHT


def test_valid_actions_after_reset():
    """A fresh board should have at least one valid action."""
    env = Game2048Env(seed=42)
    _, info = env.reset()
    valid = info["valid_actions"]
    assert isinstance(valid, list)
    assert len(valid) >= 1


def test_valid_actions_empty_when_game_over():
    """A full board with no mergeable neighbours should have no valid actions."""
    env = Game2048Env(seed=42)
    env.reset()
    env.board.board = np.array(
        [[2, 4, 2, 4],
         [4, 2, 4, 2],
         [2, 4, 2, 4],
         [4, 2, 4, 2]],
        dtype=np.int32,
    )
    valid = env.get_valid_actions()
    assert valid == []


def test_valid_actions_excludes_immovable():
    """If a row is already flush-left with no merges, LEFT is not valid."""
    env = Game2048Env(seed=42)
    env.reset()
    # First row: already flush-left, no merges
    env.board.board = np.array(
        [[2, 4, 8, 16],
         [0, 0, 0, 0],
         [0, 0, 0, 0],
         [0, 0, 0, 0]],
        dtype=np.int32,
    )
    valid = env.get_valid_actions()
    assert LEFT not in valid


def test_valid_actions_includes_mergeable():
    """If there are adjacent equal tiles, that direction should be valid."""
    env = Game2048Env(seed=42)
    env.reset()
    env.board.board = np.array(
        [[2, 2, 8, 16],
         [0, 0, 0, 0],
         [0, 0, 0, 0],
         [0, 0, 0, 0]],
        dtype=np.int32,
    )
    valid = env.get_valid_actions()
    assert LEFT in valid


def test_valid_actions_does_not_modify_state():
    """get_valid_actions() must not change the board."""
    env = Game2048Env(seed=42)
    env.reset()
    board_before = env.board.copy_board()
    _ = env.get_valid_actions()
    board_after = env.board.copy_board()
    np.testing.assert_array_equal(board_before, board_after)
