"""DQN training entry point."""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

from training.config import DEFAULT_DQN_CONFIG
from training.trainer import DQNTrainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a DQN agent for 2048")

    # Core
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--obs-mode", type=str, default=None, choices=["raw", "log2", "onehot"])
    parser.add_argument("--max-tile-power", type=int, default=None)

    # Network
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--network-type", type=str, default=None, choices=["mlp", "dueling"])
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--gamma", type=float, default=None)

    # Training
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--buffer-capacity", type=int, default=None)
    parser.add_argument("--learning-starts", type=int, default=None)
    parser.add_argument("--target-update-interval", type=int, default=None)
    parser.add_argument("--num-envs", type=int, default=None,
                        help="Number of parallel envs for data collection (default: 1)")

    # Exploration
    parser.add_argument("--epsilon-start", type=float, default=None)
    parser.add_argument("--epsilon-end", type=float, default=None)
    parser.add_argument("--epsilon-decay-steps", type=int, default=None)

    # Evaluation
    parser.add_argument("--eval-interval", type=int, default=None)
    parser.add_argument("--eval-episodes", type=int, default=None)

    # Paths
    parser.add_argument("--save-dir", type=str, default=None)
    parser.add_argument("--log-dir", type=str, default=None)

    # Device
    parser.add_argument("--device", type=str, default=None)

    # Action mask
    mask_group = parser.add_mutually_exclusive_group()
    mask_group.add_argument("--use-action-mask", action="store_true", default=None)
    mask_group.add_argument("--no-action-mask", action="store_true", default=None)

    args = parser.parse_args()

    config = dict(DEFAULT_DQN_CONFIG)

    # Override config with CLI arguments
    mapping = {
        "episodes": "max_episodes",
        "seed": "seed",
        "obs_mode": "obs_mode",
        "max_tile_power": "max_tile_power",
        "hidden_dim": "hidden_dim",
        "network_type": "network_type",
        "lr": "lr",
        "gamma": "gamma",
        "batch_size": "batch_size",
        "buffer_capacity": "buffer_capacity",
        "learning_starts": "learning_starts",
        "target_update_interval": "target_update_interval",
        "num_envs": "num_envs",
        "epsilon_start": "epsilon_start",
        "epsilon_end": "epsilon_end",
        "epsilon_decay_steps": "epsilon_decay_steps",
        "eval_interval": "eval_interval",
        "eval_episodes": "eval_episodes",
        "save_dir": "save_dir",
        "log_dir": "log_dir",
        "device": "device",
    }

    for arg_name, config_key in mapping.items():
        value = getattr(args, arg_name, None)
        if value is not None:
            config[config_key] = value

    if args.use_action_mask:
        config["use_action_mask"] = True
    elif args.no_action_mask:
        config["use_action_mask"] = False

    print(f"Training DQN with config:")
    for k, v in config.items():
        print(f"  {k}: {v}")
    print()

    trainer = DQNTrainer(config)
    trainer.train()


if __name__ == "__main__":
    main()
