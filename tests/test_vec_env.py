"""Tests for SyncVecEnv."""

import numpy as np

from game2048.vec_env import SyncVecEnv


def test_vec_env_reset_shape():
    env = SyncVecEnv(num_envs=4, seed=42, obs_mode="log2")
    obs, infos = env.reset()
    assert obs.shape == (4, 4, 4)
    assert len(infos) == 4


def test_vec_env_step_shape():
    env = SyncVecEnv(num_envs=4, seed=42, obs_mode="log2")
    obs, _ = env.reset()
    actions = [0, 1, 2, 3]
    obs, rewards, terms, truncs, infos, ep_stats = env.step(actions)
    assert obs.shape == (4, 4, 4)
    assert rewards.shape == (4,)
    assert terms.shape == (4,)
    assert truncs.shape == (4,)
    assert len(infos) == 4
    assert len(ep_stats) == 4


def test_vec_env_valid_actions():
    env = SyncVecEnv(num_envs=3, seed=42)
    env.reset()
    valid = env.get_valid_actions()
    assert isinstance(valid, list)
    assert len(valid) == 3
    for v in valid:
        assert isinstance(v, list)
        assert all(0 <= a <= 3 for a in v)


def test_vec_env_auto_reset():
    """When an env finishes, it should auto-reset without crashing."""
    env = SyncVecEnv(num_envs=2, seed=42, max_steps=5)
    obs, _ = env.reset()
    total_episodes = 0
    for _ in range(100):
        valid = env.get_valid_actions()
        actions = [v[0] if v else 0 for v in valid]
        obs, _, terms, truncs, _, ep_stats = env.step(actions)
        for stats in ep_stats:
            if stats:
                total_episodes += 1
    # With max_steps=5, we should see several episodes complete
    assert total_episodes >= 2


def test_vec_env_onehot_shape():
    env = SyncVecEnv(num_envs=2, seed=42, obs_mode="onehot", max_tile_power=15)
    obs, _ = env.reset()
    assert obs.shape == (2, 4, 4, 16)


def test_vec_env_independent_seeds():
    """Different envs should have different boards."""
    env = SyncVecEnv(num_envs=4, seed=42, obs_mode="raw")
    obs, _ = env.reset()
    # At least two envs should have different boards (probabilistically certain with 4 envs)
    unique_boards = set()
    for i in range(4):
        unique_boards.add(obs[i].tobytes())
    assert len(unique_boards) >= 2
