"""Unified evaluation script for random / heuristic / dqn agents."""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

from agents.random_agent import RandomAgent
from agents.heuristic_agent import HeuristicAgent
from agents.dqn_agent import DQNAgent
from game2048.env import Game2048Env
from training.config import DEFAULT_DQN_CONFIG
from training.utils import compute_input_dim

import torch


def build_agent(args):
    if args.agent == "random":
        return RandomAgent(seed=args.seed, use_action_mask=True)
    elif args.agent == "heuristic":
        return HeuristicAgent()
    elif args.agent == "dqn":
        if not args.checkpoint:
            raise ValueError("--checkpoint is required for dqn agent")
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        config = checkpoint.get("config", DEFAULT_DQN_CONFIG)
        obs_mode = config.get("obs_mode", "onehot")
        max_tile_power = config.get("max_tile_power", 15)
        input_dim = compute_input_dim(obs_mode, max_tile_power)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        agent = DQNAgent(
            input_dim=input_dim,
            hidden_dim=config.get("hidden_dim", 256),
            use_action_mask=config.get("use_action_mask", True),
            network_type=config.get("network_type", "mlp"),
            device=device,
        )
        agent.q_net.load_state_dict(checkpoint["model_state_dict"])
        agent.target_net.load_state_dict(checkpoint["target_state_dict"])
        agent.q_net.eval()
        agent.target_net.eval()
        return agent
    else:
        raise ValueError(f"Unknown agent type: {args.agent}")


def build_env(args):
    if args.agent == "dqn" and args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        config = checkpoint.get("config", DEFAULT_DQN_CONFIG)
        return Game2048Env(
            seed=args.seed,
            obs_mode=config.get("obs_mode", "onehot"),
            max_tile_power=config.get("max_tile_power", 15),
        )
    return Game2048Env(seed=args.seed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a 2048 agent")
    parser.add_argument("--agent", type=str, required=True, choices=["random", "heuristic", "dqn"])
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", type=str, default=None)
    args = parser.parse_args()

    agent = build_agent(args)
    env = build_env(args)

    scores: list[int] = []
    max_tiles: list[int] = []
    steps_list: list[int] = []
    total_invalid = 0
    total_steps = 0

    for ep in range(args.episodes):
        obs, info = env.reset()
        done = False
        while not done:
            info["valid_actions"] = env.get_valid_actions()
            action = agent.select_action(obs, info, training=False)

            # Track invalid moves
            if action not in info["valid_actions"]:
                total_invalid += 1

            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated

        scores.append(info["score"])
        max_tiles.append(info["max_tile"])
        steps_list.append(info["steps"])
        total_steps += info["steps"]

        if (ep + 1) % max(1, args.episodes // 10) == 0:
            print(f"Episode {ep + 1}/{args.episodes}")

    # Summary
    print(f"\nAgent: {args.agent}")
    print(f"Episodes: {args.episodes}")
    print(f"Average score: {np.mean(scores):.1f}")
    print(f"Median score: {np.median(scores):.1f}")
    print(f"Best score: {np.max(scores)}")
    print(f"Average max tile: {np.mean(max_tiles):.1f}")
    print(f"Best max tile: {np.max(max_tiles)}")
    print(f"Average steps: {np.mean(steps_list):.1f}")
    print(f"Invalid move rate: {total_invalid / max(1, total_steps):.4f}")

    # Max tile distribution
    counter = Counter(max_tiles)
    print("\nMax tile distribution:")
    for tile in sorted(counter):
        ratio = counter[tile] / args.episodes * 100
        print(f"  {tile:>5}: {ratio:5.1f}%")


if __name__ == "__main__":
    main()
