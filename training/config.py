"""Default DQN training configuration."""

import torch

DEFAULT_DQN_CONFIG: dict = {
    "seed": 42,
    "obs_mode": "onehot",
    "max_tile_power": 15,
    "gamma": 0.99,
    "lr": 1e-4,
    "hidden_dim": 256,
    "batch_size": 128,
    "buffer_capacity": 100_000,
    "learning_starts": 5_000,
    "target_update_interval": 1_000,
    "train_freq": 1,
    "epsilon_start": 1.0,
    "epsilon_end": 0.05,
    "epsilon_decay_steps": 100_000,
    "max_episodes": 20_000,
    "max_steps_per_episode": 10_000,
    "eval_interval": 100,
    "eval_episodes": 50,
    "use_action_mask": True,
    "invalid_move_penalty": -1.0,
    "terminal_penalty": -10.0,
    "device": "auto",
}


def resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device
