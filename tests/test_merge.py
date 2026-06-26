"""Tests for merge_row_left."""

import pytest

from game2048.core import merge_row_left


@pytest.mark.parametrize(
    "row, expected, expected_reward",
    [
        ([0, 0, 0, 0], [0, 0, 0, 0], 0),
        ([2, 0, 0, 0], [2, 0, 0, 0], 0),
        ([2, 2, 0, 0], [4, 0, 0, 0], 4),
        ([2, 2, 2, 0], [4, 2, 0, 0], 4),
        ([2, 2, 2, 2], [4, 4, 0, 0], 8),
        ([4, 4, 4, 0], [8, 4, 0, 0], 8),
        ([4, 0, 4, 4], [8, 4, 0, 0], 8),
        ([2, 0, 2, 4], [4, 4, 0, 0], 4),
    ],
)
def test_merge_row_left(row, expected, expected_reward):
    result, reward = merge_row_left(row)
    assert result == expected
    assert reward == expected_reward


def test_merge_row_left_no_double_merge():
    """[2, 2, 2, 2] should produce [4, 4, 0, 0], not [8, 0, 0, 0]."""
    result, reward = merge_row_left([2, 2, 2, 2])
    assert result == [4, 4, 0, 0]
    assert reward == 8
