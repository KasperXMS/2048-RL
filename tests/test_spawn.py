"""Tests for tile spawning."""

import numpy as np

from game2048.core import Board2048


def test_spawn_increases_nonzero_count():
    board = Board2048(size=4, seed=42)
    board.reset()
    before = np.count_nonzero(board.board)
    board.spawn_tile()
    after = np.count_nonzero(board.board)
    assert after == before + 1


def test_spawn_full_board_returns_false():
    board = Board2048(size=4, seed=42)
    board.board = np.full((4, 4), 2, dtype=np.int32)
    assert board.spawn_tile() is False


def test_spawn_value_is_2_or_4():
    board = Board2048(size=4, seed=42)
    board.board = np.zeros((4, 4), dtype=np.int32)
    for _ in range(100):
        board.board[0, 0] = 0  # ensure space
        board.spawn_tile()
        # The value placed should be 2 or 4
        nonzero = board.board[board.board != 0]
        assert all(v in (2, 4) for v in nonzero)
        # Reset for next iteration
        board.board = np.zeros((4, 4), dtype=np.int32)


def test_reset_spawns_two_tiles():
    board = Board2048(size=4, seed=42)
    board.reset()
    assert np.count_nonzero(board.board) == 2
