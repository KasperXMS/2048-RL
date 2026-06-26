"""Tests for Board2048 movement logic."""

import numpy as np

from game2048.core import Board2048
from game2048.types import UP, DOWN, LEFT, RIGHT


def test_move_left():
    board = Board2048(size=4, seed=0)
    board.board = np.array(
        [[2, 0, 2, 0],
         [0, 4, 0, 4],
         [2, 2, 2, 2],
         [0, 0, 0, 0]],
        dtype=np.int32,
    )
    new_board, reward, moved = board.move_without_spawn(LEFT)

    expected = np.array(
        [[4, 0, 0, 0],
         [8, 0, 0, 0],
         [4, 4, 0, 0],
         [0, 0, 0, 0]],
        dtype=np.int32,
    )
    assert moved is True
    assert reward == 20  # 4 + 8 + 8
    np.testing.assert_array_equal(new_board, expected)


def test_move_left_illegal():
    """Moving LEFT on a board where tiles are already flush-left should not move."""
    board = Board2048(size=4, seed=0)
    board.board = np.array(
        [[2, 4, 8, 16],
         [0, 0, 0, 0],
         [0, 0, 0, 0],
         [0, 0, 0, 0]],
        dtype=np.int32,
    )
    original = board.board.copy()
    new_board, reward, moved = board.move_without_spawn(LEFT)
    assert moved is False
    assert reward == 0
    np.testing.assert_array_equal(board.board, original)


def test_move_right():
    board = Board2048(size=4, seed=0)
    board.board = np.array(
        [[0, 2, 0, 2],
         [0, 0, 0, 0],
         [0, 0, 0, 0],
         [0, 0, 0, 0]],
        dtype=np.int32,
    )
    new_board, reward, moved = board.move_without_spawn(RIGHT)
    expected = np.array(
        [[0, 0, 0, 4],
         [0, 0, 0, 0],
         [0, 0, 0, 0],
         [0, 0, 0, 0]],
        dtype=np.int32,
    )
    assert moved is True
    assert reward == 4
    np.testing.assert_array_equal(new_board, expected)


def test_move_up():
    board = Board2048(size=4, seed=0)
    board.board = np.array(
        [[2, 0, 0, 0],
         [0, 0, 0, 0],
         [2, 0, 0, 0],
         [0, 0, 0, 0]],
        dtype=np.int32,
    )
    new_board, reward, moved = board.move_without_spawn(UP)
    expected = np.array(
        [[4, 0, 0, 0],
         [0, 0, 0, 0],
         [0, 0, 0, 0],
         [0, 0, 0, 0]],
        dtype=np.int32,
    )
    assert moved is True
    assert reward == 4
    np.testing.assert_array_equal(new_board, expected)


def test_move_down():
    board = Board2048(size=4, seed=0)
    board.board = np.array(
        [[2, 0, 0, 0],
         [0, 0, 0, 0],
         [2, 0, 0, 0],
         [0, 0, 0, 0]],
        dtype=np.int32,
    )
    new_board, reward, moved = board.move_without_spawn(DOWN)
    expected = np.array(
        [[0, 0, 0, 0],
         [0, 0, 0, 0],
         [0, 0, 0, 0],
         [4, 0, 0, 0]],
        dtype=np.int32,
    )
    assert moved is True
    assert reward == 4
    np.testing.assert_array_equal(new_board, expected)


def test_move_illegal_does_not_change_board():
    """An illegal move must not change the board state."""
    board = Board2048(size=4, seed=0)
    board.board = np.array(
        [[2, 4, 8, 16],
         [0, 0, 0, 0],
         [0, 0, 0, 0],
         [0, 0, 0, 0]],
        dtype=np.int32,
    )
    original = board.board.copy()
    board.move_without_spawn(LEFT)
    np.testing.assert_array_equal(board.board, original)
