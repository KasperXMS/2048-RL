"""Tests for game-over detection (can_move)."""

import numpy as np

from game2048.core import Board2048


def test_can_move_no_legal_moves():
    board = Board2048(size=4, seed=0)
    board.board = np.array(
        [[2, 4, 2, 4],
         [4, 2, 4, 2],
         [2, 4, 2, 4],
         [4, 2, 4, 2]],
        dtype=np.int32,
    )
    assert board.can_move() is False


def test_can_move_has_empty_cell():
    board = Board2048(size=4, seed=0)
    board.board = np.array(
        [[2, 4, 2, 4],
         [4, 0, 4, 2],
         [2, 4, 2, 4],
         [4, 2, 4, 2]],
        dtype=np.int32,
    )
    assert board.can_move() is True


def test_can_move_has_mergeable_neighbours():
    board = Board2048(size=4, seed=0)
    board.board = np.array(
        [[2, 2, 4, 8],
         [4, 8, 16, 32],
         [8, 16, 32, 64],
         [16, 32, 64, 128]],
        dtype=np.int32,
    )
    assert board.can_move() is True
