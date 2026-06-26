"""Tests for ReplayBuffer."""

import numpy as np

from training.replay_buffer import ReplayBuffer


def test_buffer_add_and_len():
    buf = ReplayBuffer(capacity=10, seed=42)
    assert len(buf) == 0
    state = np.zeros((4, 4), dtype=np.float32)
    buf.add(state, 0, 1.0, state, False, [0, 1])
    assert len(buf) == 1


def test_buffer_capacity_overflow():
    buf = ReplayBuffer(capacity=3, seed=42)
    state = np.zeros((4, 4), dtype=np.float32)
    for i in range(5):
        buf.add(state, i % 4, float(i), state, False, [0])
    assert len(buf) == 3


def test_buffer_sample():
    buf = ReplayBuffer(capacity=100, seed=42)
    state = np.ones((4, 4), dtype=np.float32)
    for i in range(50):
        buf.add(state, i % 4, float(i), state, i % 2 == 0, [0, 1])
    batch = buf.sample(10)
    assert batch["states"].shape == (10, 4, 4)
    assert batch["actions"].shape == (10,)
    assert batch["rewards"].shape == (10,)
    assert batch["next_states"].shape == (10, 4, 4)
    assert batch["dones"].shape == (10,)
    assert len(batch["valid_next_actions"]) == 10


def test_buffer_valid_next_actions_format():
    buf = ReplayBuffer(capacity=10, seed=42)
    state = np.zeros((4, 4), dtype=np.float32)
    buf.add(state, 0, 1.0, state, False, [1, 3])
    buf.add(state, 1, 2.0, state, True, [])
    batch = buf.sample(2)
    for vna in batch["valid_next_actions"]:
        assert isinstance(vna, list)
