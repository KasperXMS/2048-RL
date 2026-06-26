"""Tests for the Game2048Env interface."""

import numpy as np
import pytest

from game2048.env import Game2048Env


def test_reset_returns_obs_and_info():
    env = Game2048Env(seed=42)
    result = env.reset()
    assert isinstance(result, tuple)
    assert len(result) == 2
    obs, info = result
    assert isinstance(obs, np.ndarray)
    assert isinstance(info, dict)


def test_reset_obs_shape():
    env = Game2048Env(seed=42)
    obs, info = env.reset()
    assert obs.shape == (4, 4)


def test_reset_has_two_nonzero_tiles():
    env = Game2048Env(seed=42)
    obs, info = env.reset()
    raw_board = info["board"]
    assert np.count_nonzero(raw_board) == 2


def test_step_returns_five_tuple():
    env = Game2048Env(seed=42)
    env.reset()
    result = env.step(0)
    assert isinstance(result, tuple)
    assert len(result) == 5


def test_invalid_action_raises_value_error():
    env = Game2048Env(seed=42)
    env.reset()
    with pytest.raises(ValueError):
        env.step(5)
    with pytest.raises(ValueError):
        env.step(-1)


def test_terminated_is_bool():
    env = Game2048Env(seed=42)
    env.reset()
    _, _, terminated, _, _ = env.step(0)
    assert isinstance(terminated, bool)


def test_truncated_is_bool():
    env = Game2048Env(seed=42)
    env.reset()
    _, _, _, truncated, _ = env.step(0)
    assert isinstance(truncated, bool)


def test_info_contains_required_keys():
    env = Game2048Env(seed=42)
    env.reset()
    _, _, _, _, info = env.step(0)
    for key in ("score", "steps", "max_tile", "empty_cells", "moved"):
        assert key in info, f"Missing key: {key}"


def test_log_obs_encoding():
    env = Game2048Env(seed=42, obs_mode="log2")
    env.reset()
    # Manually set a known board
    env.board.board = np.array(
        [[0, 2, 4, 8],
         [16, 32, 64, 128],
         [256, 512, 1024, 2048],
         [0, 0, 0, 0]],
        dtype=np.int32,
    )
    obs = env.get_observation()
    assert obs[0, 0] == 0
    assert obs[0, 1] == 1   # log2(2)
    assert obs[0, 2] == 2   # log2(4)
    assert obs[0, 3] == 3   # log2(8)
    assert obs[2, 3] == 11  # log2(2048)


def test_truncated_with_max_steps():
    env = Game2048Env(seed=42, max_steps=1)
    env.reset()
    _, _, _, truncated, _ = env.step(0)
    # After one successful move, steps == 1 >= max_steps == 1
    assert truncated is True
