"""Tests for DQN network shapes and agent behaviour."""

import numpy as np
import torch

from agents.dqn_agent import DQNAgent
from training.networks import MLPDQN
from training.utils import compute_input_dim


def test_input_dim_log2():
    assert compute_input_dim("log2", max_tile_power=15) == 16


def test_input_dim_onehot():
    assert compute_input_dim("onehot", max_tile_power=15) == 256


def test_mlp_dqn_forward_shape():
    net = MLPDQN(input_dim=256, hidden_dim=64, num_actions=4)
    x = torch.randn(8, 256)
    out = net(x)
    assert out.shape == (8, 4)


def test_dqn_select_action_range():
    agent = DQNAgent(input_dim=16, device="cpu", seed=42)
    obs = np.zeros((4, 4), dtype=np.float32)
    for _ in range(20):
        action = agent.select_action(obs, training=False)
        assert 0 <= action <= 3


def test_dqn_action_mask():
    agent = DQNAgent(input_dim=16, use_action_mask=True, device="cpu", seed=42)
    obs = np.zeros((4, 4), dtype=np.float32)
    info = {"valid_actions": [2]}  # only LEFT is valid
    for _ in range(20):
        action = agent.select_action(obs, info, training=False)
        assert action == 2


def test_dqn_train_step_returns_loss():
    agent = DQNAgent(input_dim=16, device="cpu", seed=42)
    batch = {
        "states": np.random.randn(8, 4, 4).astype(np.float32),
        "actions": np.array([0, 1, 2, 3, 0, 1, 2, 3], dtype=np.int64),
        "rewards": np.ones(8, dtype=np.float32),
        "next_states": np.random.randn(8, 4, 4).astype(np.float32),
        "dones": np.zeros(8, dtype=np.float32),
        "valid_next_actions": [[0, 1, 2, 3]] * 8,
    }
    loss = agent.train_step(batch)
    assert isinstance(loss, float)
    assert loss > 0
